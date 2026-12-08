import type { FeatureKey, FeatureMeta, NeighborhoodTier, RawHousingRecord } from './types';

export const NEIGHBORHOOD_SCORE_MAP: Record<NeighborhoodTier, number> = {
  Emerging: 1,
  Suburban: 2,
  Established: 3,
  Prime: 4,
};

export const NEIGHBORHOOD_TIERS: NeighborhoodTier[] = [
  'Prime',
  'Established',
  'Suburban',
  'Emerging',
];

export const FEATURE_CATALOG: FeatureMeta[] = [
  {
    key: 'area_sqft',
    label: 'Living Area',
    shortLabel: 'Area (sqft)',
    unit: 'sqft',
    min: 650,
    max: 6500,
    step: 50,
    description: 'Finished interior living square footage',
  },
  {
    key: 'neighborhood_score',
    label: 'Neighborhood Tier',
    shortLabel: 'Location Tier',
    unit: 'tier',
    min: 1,
    max: 4,
    step: 1,
    description: 'Market desirability index (1 Emerging – 4 Prime)',
  },
  {
    key: 'bathrooms',
    label: 'Bathrooms',
    shortLabel: 'Baths',
    unit: 'baths',
    min: 1,
    max: 6,
    step: 0.5,
    description: 'Total full and half bathrooms',
  },
  {
    key: 'condition_score',
    label: 'Property Condition',
    shortLabel: 'Condition',
    unit: '/ 5',
    min: 1,
    max: 5,
    step: 1,
    description: 'Inspector structural & finish rating (1–5)',
  },
  {
    key: 'garage_spaces',
    label: 'Garage Capacity',
    shortLabel: 'Garage',
    unit: 'cars',
    min: 0,
    max: 4,
    step: 1,
    description: 'Covered off-street garage bays',
  },
  {
    key: 'property_age',
    label: 'Property Age',
    shortLabel: 'Age (yrs)',
    unit: 'yrs',
    min: 0,
    max: 110,
    step: 1,
    description: 'Years elapsed since original construction',
  },
  {
    key: 'stories',
    label: 'Stories',
    shortLabel: 'Stories',
    unit: 'floors',
    min: 1,
    max: 3,
    step: 1,
    description: 'Above-grade floor levels',
  },
  {
    key: 'lot_size_sqft',
    label: 'Lot Size',
    shortLabel: 'Lot (sqft)',
    unit: 'sqft',
    min: 1800,
    max: 35000,
    step: 250,
    description: 'Total parcel land area in square feet',
  },
  {
    key: 'bedrooms',
    label: 'Bedrooms',
    shortLabel: 'Beds',
    unit: 'beds',
    min: 1,
    max: 7,
    step: 1,
    description: 'Dedicated above-grade sleeping rooms',
  },
  {
    key: 'distance_to_center_mi',
    label: 'Distance to CBD',
    shortLabel: 'Dist. CBD',
    unit: 'mi',
    min: 0.5,
    max: 25,
    step: 0.5,
    description: 'Driving distance to central business district',
  },
  {
    key: 'has_pool',
    label: 'Swimming Pool',
    shortLabel: 'Pool',
    unit: '0/1',
    min: 0,
    max: 1,
    step: 1,
    description: 'In-ground residential swimming pool presence',
  },
];

export const DEFAULT_SELECTED_FEATURES: FeatureKey[] = FEATURE_CATALOG.map((f) => f.key);

// Deterministic PRNG (Mulberry32) so dataset & splits are 100% reproducible
export function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state |= 0;
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normalRandom(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

/**
 * Generates a realistic 560-row residential housing dataset with intentional
 * missing values, duplicate entries, and extreme outliers so the cleaning pipeline
 * demonstrates genuine end-to-end preprocessing.
 */
export function generateHousingDataset(count = 548, seed = 42): RawHousingRecord[] {
  const rng = createSeededRng(seed);
  const records: RawHousingRecord[] = [];
  const referenceYear = 2026;

  for (let i = 0; i < count; i++) {
    const tierRoll = rng();
    let tier: NeighborhoodTier;
    if (tierRoll < 0.18) tier = 'Prime';
    else if (tierRoll < 0.50) tier = 'Established';
    else if (tierRoll < 0.82) tier = 'Suburban';
    else tier = 'Emerging';

    const tierScore = NEIGHBORHOOD_SCORE_MAP[tier];

    const bedrooms = Math.min(6, Math.max(1, Math.round(2.4 + tierScore * 0.35 + normalRandom(rng) * 0.85)));
    const areaBase = 750 + bedrooms * 360 + tierScore * 190 + normalRandom(rng) * 340;
    const areaSqft = Math.round(Math.min(5800, Math.max(720, areaBase)) / 10) * 10;

    const bathroomsRaw = 1 + (bedrooms - 1) * 0.55 + (areaSqft > 2400 ? 0.5 : 0) + normalRandom(rng) * 0.4;
    const bathrooms = Math.min(5.5, Math.max(1, Math.round(bathroomsRaw * 2) / 2));

    const stories = areaSqft > 2300 ? (rng() < 0.72 ? 2 : rng() < 0.88 ? 3 : 1) : (rng() < 0.45 ? 2 : 1);
    const lotSize = Math.round(Math.min(28000, Math.max(2000, 2600 + areaSqft * 2.1 + (4 - tierScore) * 450 + normalRandom(rng) * 1400)) / 50) * 50;

    const yearBuilt = Math.min(2025, Math.max(1935, Math.round(1975 + tierScore * 5 + normalRandom(rng) * 18)));
    const propertyAge = referenceYear - yearBuilt;

    const garageSpaces = Math.min(4, Math.max(0, Math.round(0.9 + tierScore * 0.35 + (areaSqft > 2200 ? 0.5 : 0) + normalRandom(rng) * 0.55)));
    const conditionScore = Math.min(5, Math.max(1, Math.round(2.6 + tierScore * 0.4 + (yearBuilt > 2005 ? 0.5 : 0) + normalRandom(rng) * 0.75)));
    const hasPool = rng() < (tierScore >= 3 && areaSqft > 2400 ? 0.28 : 0.07) ? 1 : 0;

    const distanceToCenter = Math.round(
      Math.min(22, Math.max(0.8, 13.5 - tierScore * 2.6 + normalRandom(rng) * 2.8)) * 10
    ) / 10;

    // Ground-truth pricing structure with realistic market noise
    const noise = normalRandom(rng) * 26500;
    let price =
      52000 +
      areaSqft * 158 +
      tierScore * 64500 +
      bathrooms * 22500 +
      conditionScore * 19800 +
      garageSpaces * 14200 +
      stories * 11500 +
      lotSize * 3.1 +
      bedrooms * 6200 +
      hasPool * 24500 -
      propertyAge * 920 -
      distanceToCenter * 4850 +
      noise;

    price = Math.round(Math.max(115000, price) / 500) * 500;

    const record: RawHousingRecord = {
      id: `MLS-${10401 + i}`,
      area_sqft: areaSqft,
      bedrooms,
      bathrooms,
      stories,
      lot_size_sqft: lotSize,
      year_built: yearBuilt,
      garage_spaces: garageSpaces,
      condition_score: conditionScore,
      neighborhood_tier: tier,
      has_pool: hasPool,
      distance_to_center_mi: distanceToCenter,
      price,
    };

    // Inject realistic data quality anomalies for cleaning pipeline
    if (i % 37 === 5) record.lot_size_sqft = null;
    if (i % 53 === 11) record.garage_spaces = null;
    if (i % 67 === 19) record.bathrooms = null;
    if (i % 89 === 23) record.neighborhood_tier = null;
    if (i % 140 === 17) record.area_sqft = null;
    if (i === 44 || i === 188 || i === 312 || i === 429) {
      // Genuine extreme luxury/anomalous outliers
      record.price = Math.round((record.price ?? 450000) * 2.35 / 500) * 500;
      record.area_sqft = (record.area_sqft ?? 2200) + 1900;
    }

    records.push(record);
  }

  // Inject 12 exact duplicate listings to demonstrate deduplication
  for (let d = 0; d < 12; d++) {
    const src = records[d * 19 + 3];
    if (src) {
      records.splice(d * 21 + 7, 0, { ...src });
    }
  }

  return records;
}

/**
 * Parses a user-uploaded CSV string into RawHousingRecord[].
 * Maps common housing CSV column aliases (e.g., sqft_living, Area, LotArea, SalePrice, Price).
 */
export function parseHousingCsv(csvText: string): RawHousingRecord[] {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  if (lines.length < 15) {
    throw new Error('CSV must contain a header row and at least 15 property records.');
  }

  const headers = lines[0].split(',').map((h) => h.trim().toLowerCase().replace(/['"]/g, ''));

  const findCol = (candidates: string[]): number => {
    for (const c of candidates) {
      const idx = headers.indexOf(c);
      if (idx !== -1) return idx;
    }
    return -1;
  };

  const colPrice = findCol(['price', 'saleprice', 'sale_price', 'median_house_value', 'target']);
  const colArea = findCol(['area_sqft', 'area', 'sqft_living', 'grlivarea', 'sqft', 'living_area']);
  const colBed = findCol(['bedrooms', 'beds', 'bedroomabvgr']);
  const colBath = findCol(['bathrooms', 'baths', 'fullbath']);
  const colStories = findCol(['stories', 'floors']);
  const colLot = findCol(['lot_size_sqft', 'lotarea', 'sqft_lot', 'lot_size']);
  const colYear = findCol(['year_built', 'yearbuilt', 'yr_built']);
  const colGarage = findCol(['garage_spaces', 'garagecars', 'garage']);
  const colCond = findCol(['condition_score', 'condition', 'overallcond', 'overallqual']);
  const colTier = findCol(['neighborhood_tier', 'neighborhood', 'tier', 'location']);
  const colPool = findCol(['has_pool', 'pool', 'waterfront']);
  const colDist = findCol(['distance_to_center_mi', 'distance', 'dist_cbd']);
  const colId = findCol(['id', 'mls_id', 'property_id']);

  if (colPrice === -1 || colArea === -1) {
    throw new Error('CSV must include at least "price" (or SalePrice) and "area_sqft" (or area/sqft_living) columns.');
  }

  const parseNum = (val: string | undefined): number | null => {
    if (val === undefined) return null;
    const cleaned = val.replace(/[$,\s"']/g, '');
    if (cleaned === '' || cleaned.toLowerCase() === 'na' || cleaned.toLowerCase() === 'null' || cleaned.toLowerCase() === 'nan') {
      return null;
    }
    const n = Number(cleaned);
    return Number.isFinite(n) ? n : null;
  };

  const parseTier = (val: string | undefined): NeighborhoodTier | null => {
    if (!val) return 'Suburban';
    const v = val.trim().toLowerCase().replace(/['"]/g, '');
    if (v === '' || v === 'na' || v === 'null') return null;
    if (v.includes('prime') || v === '4' || v === 'luxury') return 'Prime';
    if (v.includes('estab') || v === '3' || v === 'urban') return 'Established';
    if (v.includes('emerg') || v === '1' || v === 'rural') return 'Emerging';
    return 'Suburban';
  };

  const rows: RawHousingRecord[] = [];
  for (let i = 1; i < lines.length; i++) {
    const cells = lines[i].split(',').map((c) => c.trim().replace(/^['"]|['"]$/g, ''));
    if (cells.length < 2) continue;

    rows.push({
      id: colId !== -1 && cells[colId] ? cells[colId] : `CSV-${1000 + i}`,
      area_sqft: parseNum(cells[colArea]),
      bedrooms: colBed !== -1 ? parseNum(cells[colBed]) : 3,
      bathrooms: colBath !== -1 ? parseNum(cells[colBath]) : 2,
      stories: colStories !== -1 ? Math.max(1, Math.round(parseNum(cells[colStories]) ?? 1)) : 1,
      lot_size_sqft: colLot !== -1 ? parseNum(cells[colLot]) : 6000,
      year_built: colYear !== -1 ? Math.round(parseNum(cells[colYear]) ?? 1995) : 1995,
      garage_spaces: colGarage !== -1 ? parseNum(cells[colGarage]) : 1,
      condition_score: colCond !== -1 ? Math.min(5, Math.max(1, Math.round(parseNum(cells[colCond]) ?? 3))) : 3,
      neighborhood_tier: colTier !== -1 ? parseTier(cells[colTier]) : 'Suburban',
      has_pool: colPool !== -1 ? ((parseNum(cells[colPool]) ?? 0) > 0 ? 1 : 0) : 0,
      distance_to_center_mi: colDist !== -1 ? Math.max(0.2, parseNum(cells[colDist]) ?? 6.5) : 6.5,
      price: parseNum(cells[colPrice]),
    });
  }

  return rows;
}
