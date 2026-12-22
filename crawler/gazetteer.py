"""Offline city / country lookup backed by GeoNames (via the `geonamescache` package).

Replaces the crawler's hand-maintained city->country table and the bridge's ISO2->name
table. Everything runs offline from the data bundled with geonamescache; nothing is
sent to a geocoding service.

City resolution is deliberately conservative and transparent:
  * exact (accent- and case-insensitive) match on the GeoNames primary name, searched
    through the 15k-, 1k- and then the 500-population table; only if no table has a
    primary-name match are alternate names tried. (Alternate names include nicknames:
    "Crescent City" is an alternate name of New Orleans, so letting a big-city alternate
    beat a small-town primary name misplaces Crescent City, CA by 3,000 km.)
  * restricted to the given ISO2 country code when one is known;
  * ties broken by population (so "London" -> London, GB rather than London, CA);
  * `ambiguous` is set when a rival candidate has at least 10% of the chosen city's
    population (e.g. Portland, OR vs Portland, ME) — such names need a human check. When
    that 10% lies below the floor of the table the city was found in, rivals are looked up
    in the 500-population table.
The match kind and GeoNames id are returned so callers can record provenance.

Validated against the 2,346 hand-geocoded cities of PedX-Insight's mapping.csv
(see README, "Geocoding").
"""

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

# GeoNames language tags -> the codes YouTube's relevanceLanguage accepts (ISO 639-1,
# plus zh-Hans / zh-Hant for Chinese scripts).
_CHINESE_SCRIPT = {'zh-CN': 'zh-Hans', 'zh-SG': 'zh-Hans', 'zh-TW': 'zh-Hant', 'zh-HK': 'zh-Hant', 'zh-MO': 'zh-Hant'}


# Alternate spellings people write in cities files; GeoNames only knows ISO codes.
_COUNTRY_ALIASES = {'uk': 'GB', 'usa': 'US'}
_NON_ALNUM = re.compile(r'[\W_]+')

# GeoNames tables are large (the 500-population table is ~80 MB of JSON) and geonamescache
# parses its file again on every call, so loaded tables and the name indexes built from them
# are kept here and shared by every instance in the process.
_SHARED_TABLES: dict[int, dict[str, dict]] = {}  # geonameid -> city
_SHARED_BY_COUNTRY: dict[int, dict[str, list[dict]]] = {}
_SHARED_INDEX: dict[tuple[int, str, str | None], dict[str, list[dict]]] = {}


@dataclass(frozen=True)
class CityInfo:
    name: str
    geonameid: int
    country_code: str
    latitude: float
    longitude: float
    population: int
    match: str  # 'name' or 'alternate'
    ambiguous: bool = False  # a rival candidate has >= 10% of this city's population
    admin1_code: str = ''


@dataclass(frozen=True)
class CountryInfo:
    iso2: str
    iso3: str
    name: str
    continent_code: str
    continent: str
    population: int
    languages: tuple[str, ...]  # GeoNames order, most widely spoken first

    @property
    def primary_language(self) -> str | None:
        """Primary language as a YouTube relevanceLanguage code, e.g. 'ja', 'zh-Hant'."""
        return to_relevance_language(self.languages[0]) if self.languages else None


def to_relevance_language(tag: str) -> str | None:
    """'de-DE' -> 'de', 'zh-TW' -> 'zh-Hant', 'fil' -> None (not a 2-letter code)."""
    tag = (tag or '').strip()
    if tag in _CHINESE_SCRIPT:
        return _CHINESE_SCRIPT[tag]
    base = tag.split('-')[0].lower()
    if base == 'zh':
        return 'zh-Hans'
    return base if len(base) == 2 else None


def normalize_name(name: str) -> str:
    """Case-, accent- and punctuation-insensitive key: 'São  Paulo' -> 'sao paulo'."""
    text = str(name)
    if not text.isascii():
        text = ''.join(c for c in unicodedata.normalize('NFKD', text) if not unicodedata.combining(c))
    return _NON_ALNUM.sub(' ', text.casefold()).strip()


def _population(city: dict) -> int:
    return int(city.get('population') or 0)


class Gazetteer:
    """Lazy wrapper around geonamescache. Construct once and reuse (data loads on demand)."""

    # Each table contains the previous one; the larger ones are only loaded when needed. The 1k
    # table also lists administrative seats whatever their recorded population (often 0), and
    # those should win over a same-named village that only the 500 table has.
    POPULATION_TIERS = (15000, 1000, 500)
    AMBIGUITY_RATIO = 0.1

    def __init__(self):
        try:
            import geonamescache
        except ImportError:  # core dependency, but degrade gracefully (e.g. minimal test envs)
            geonamescache = None
        self._module = geonamescache
        self._countries: dict | None = None
        self._continents: dict | None = None
        self._country_codes: dict[str, str] | None = None
        self._city_cache: dict[tuple, CityInfo | None] = {}

    @property
    def available(self) -> bool:
        return self._module is not None

    def _table(self, tier: int) -> dict[str, dict]:
        if tier not in _SHARED_TABLES:
            _SHARED_TABLES[tier] = self._module.GeonamesCache(min_city_population=tier).get_cities()
        return _SHARED_TABLES[tier]

    def _country_table(self) -> dict[str, dict]:
        if self._countries is None:
            self._countries = self._module.GeonamesCache().get_countries()
        return self._countries

    def _cities(self, tier: int, cc: str | None):
        """The tier's cities, restricted to one country when it is known."""
        if cc is None:
            return self._table(tier).values()
        if tier not in _SHARED_BY_COUNTRY:
            grouped = defaultdict(list)
            for city in self._table(tier).values():
                grouped[city.get('countrycode')].append(city)
            _SHARED_BY_COUNTRY[tier] = dict(grouped)
        return _SHARED_BY_COUNTRY[tier].get(cc, ())

    def _name_index(self, tier: int, kind: str, cc: str | None) -> dict[str, list[dict]]:
        """normalized name -> cities, for primary ('name') or 'alternate' names.

        Built per country and per kind on first use: normalising every alternate name of
        every city in the world (3.9 million strings) to place one town took over 10 s.
        """
        key = (tier, kind, cc)
        if key not in _SHARED_INDEX:
            index: dict[str, list[dict]] = {}
            for city in self._cities(tier, cc):
                primary = normalize_name(city['name'])
                if kind == 'name':
                    names = {primary}
                else:
                    names = {normalize_name(a) for a in city.get('alternatenames') or []} - {primary, ''}
                for name in names:
                    index.setdefault(name, []).append(city)
            _SHARED_INDEX[key] = index
        return _SHARED_INDEX[key]

    def country(self, iso2: str | None) -> CountryInfo | None:
        if not self.available or not iso2:
            return None
        raw = self._country_table().get(iso2.strip().upper())
        if not raw:
            return None
        if self._continents is None:
            continents = self._module.GeonamesCache().get_continents()
            self._continents = {code: c.get('name', code) for code, c in continents.items()}
        languages = tuple(tag for tag in (raw.get('languages') or '').split(',') if tag)
        continent_code = raw.get('continentcode', '')
        return CountryInfo(
            iso2=raw['iso'],
            iso3=raw.get('iso3', ''),
            name=raw.get('name', ''),
            continent_code=continent_code,
            continent=self._continents.get(continent_code, continent_code),
            population=int(raw.get('population') or 0),
            languages=languages,
        )

    def country_code(self, value) -> str:
        """Resolve an ISO2 or ISO3 code, a full country name or a common alias to ISO2 ('' if unknown)."""
        if not value or not self.available:
            return ''
        if self._country_codes is None:
            codes = dict(_COUNTRY_ALIASES)
            for raw in self._country_table().values():
                for key in ('iso', 'iso3', 'name'):
                    codes.setdefault(normalize_name(raw.get(key, '')), raw['iso'])
            self._country_codes = codes
        return self._country_codes.get(normalize_name(value), '')

    def resolve_city(
        self, name: str, country_code: str | None = None, admin1_code: str | None = None, geonameid=None
    ) -> CityInfo | None:
        """Best GeoNames match for a city name (optionally within one country), or None."""
        if not self.available or not name or not name.strip():
            return None
        cc = country_code.strip().upper() if country_code and country_code.strip() else None
        if cc == 'UNKNOWN':
            cc = None
        admin = str(admin1_code or '').strip().upper()
        key = (normalize_name(name), cc, admin, str(geonameid or ''))
        if key not in self._city_cache:
            self._city_cache[key] = self._resolve(*key)
        return self._city_cache[key]

    def _resolve(self, name: str, cc: str | None, admin: str, geonameid: str) -> CityInfo | None:
        def in_admin(city):
            return not admin or str(city.get('admin1code', '')).upper() == admin

        full = self.POPULATION_TIERS[-1]
        if geonameid:
            for tier in (self.POPULATION_TIERS[0], full):
                raw = self._table(tier).get(geonameid)
                if raw and (not cc or raw.get('countrycode') == cc) and in_admin(raw):
                    return self._info(raw, [], 'geonameid')
            return None
        for kind in ('name', 'alternate'):
            for tier in self.POPULATION_TIERS:
                pool = [c for c in self._name_index(tier, kind, cc).get(name, []) if in_admin(c)]
                if not pool:
                    continue
                best = max(pool, key=_population)
                if tier != full and _population(best) * self.AMBIGUITY_RATIO < tier:
                    pool = [c for c in self._name_index(full, kind, cc).get(name, []) if in_admin(c)]
                return self._info(best, pool, kind)
        return None

    def _info(self, best: dict, pool: list[dict], kind: str) -> CityInfo:
        best_pop = _population(best)
        ambiguous = any(
            c['geonameid'] != best['geonameid'] and _population(c) >= self.AMBIGUITY_RATIO * best_pop for c in pool
        )
        return CityInfo(
            name=best['name'],
            geonameid=int(best['geonameid']),
            country_code=best['countrycode'],
            latitude=float(best['latitude']),
            longitude=float(best['longitude']),
            population=best_pop,
            match=kind,
            ambiguous=ambiguous,
            admin1_code=str(best.get('admin1code') or ''),
        )
