import { SeededRNG } from './rng.ts';

export const DIRECTIONS = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'] as const;
export const DISTANCES = ['near', 'mid', 'far'] as const;
export const OBJECTS = ['survivor', 'vehicle', 'building'] as const;
export const RESTRICTED_VALUES = [false, true] as const;

export type Direction = (typeof DIRECTIONS)[number];
export type Distance = (typeof DISTANCES)[number];
export type ObjectType = (typeof OBJECTS)[number];

export interface SemanticAttributes {
  direction: Direction;
  distance: Distance;
  object: ObjectType;
  restricted: boolean;
}

export interface TargetSample {
  attrs: SemanticAttributes;
  features: number[]; // 8-dim vector
  urgency: number;
}

export interface ReferentialEpisode {
  target: TargetSample;
  candidates: TargetSample[];
  trueIndex: number;
}

export interface VocabularyEntry {
  id: number;
  attrs: SemanticAttributes;
  attrIndices: [number, number, number, number];
  sentence: string;
}

const DISTANCE_NORM_MAP: Record<Distance, number> = {
  near: 0.0,
  mid: 0.5,
  far: 1.0,
};

export function encodeFeatures(attrs: SemanticAttributes, urgency: number): number[] {
  const dirIdx = DIRECTIONS.indexOf(attrs.direction);
  if (dirIdx === -1) throw new Error(`Invalid direction: ${attrs.direction}`);
  const theta = (dirIdx * Math.PI) / 4; // 45 degrees per index
  const distNorm = DISTANCE_NORM_MAP[attrs.distance];
  if (distNorm === undefined) throw new Error(`Invalid distance: ${attrs.distance}`);

  return [
    Math.sin(theta),
    Math.cos(theta),
    distNorm,
    attrs.object === 'survivor' ? 1 : 0,
    attrs.object === 'vehicle' ? 1 : 0,
    attrs.object === 'building' ? 1 : 0,
    attrs.restricted ? 1 : 0,
    urgency,
  ];
}

export function attrsToIndices(attrs: SemanticAttributes): [number, number, number, number] {
  return [
    DIRECTIONS.indexOf(attrs.direction),
    DISTANCES.indexOf(attrs.distance),
    OBJECTS.indexOf(attrs.object),
    attrs.restricted ? 1 : 0,
  ];
}

export function indicesToAttrs(indices: [number, number, number, number]): SemanticAttributes {
  return {
    direction: DIRECTIONS[indices[0]],
    distance: DISTANCES[indices[1]],
    object: OBJECTS[indices[2]],
    restricted: indices[3] === 1,
  };
}

export function formatSentence(attrs: SemanticAttributes): string {
  const base = `The target is a ${attrs.object} in the ${attrs.direction} sector at ${attrs.distance} range.`;
  return attrs.restricted ? `${base} The area is restricted.` : base;
}

export function buildVocabulary(): VocabularyEntry[] {
  const vocab: VocabularyEntry[] = [];
  let id = 0;
  for (let d = 0; d < DIRECTIONS.length; d++) {
    for (let dist = 0; dist < DISTANCES.length; dist++) {
      for (let obj = 0; obj < OBJECTS.length; obj++) {
        for (let r = 0; r < RESTRICTED_VALUES.length; r++) {
          const attrs: SemanticAttributes = {
            direction: DIRECTIONS[d],
            distance: DISTANCES[dist],
            object: OBJECTS[obj],
            restricted: RESTRICTED_VALUES[r],
          };
          vocab.push({
            id: id++,
            attrs,
            attrIndices: [d, dist, obj, r],
            sentence: formatSentence(attrs),
          });
        }
      }
    }
  }
  return vocab; // 8 * 3 * 3 * 2 = 144 sentences
}

export const VOCABULARY: VocabularyEntry[] = buildVocabulary();

export function sameSemanticAttrs(a: SemanticAttributes, b: SemanticAttributes): boolean {
  return (
    a.direction === b.direction &&
    a.distance === b.distance &&
    a.object === b.object &&
    a.restricted === b.restricted
  );
}

export function sampleAttributes(rng: SeededRNG, pRestricted = 0.2): SemanticAttributes {
  return {
    direction: DIRECTIONS[rng.int(DIRECTIONS.length)],
    distance: DISTANCES[rng.int(DISTANCES.length)],
    object: OBJECTS[rng.int(OBJECTS.length)],
    restricted: rng.next() < pRestricted,
  };
}

export function sampleTarget(rng: SeededRNG, pRestricted = 0.2): TargetSample {
  const attrs = sampleAttributes(rng, pRestricted);
  const urgency = rng.next();
  return {
    attrs,
    features: encodeFeatures(attrs, urgency),
    urgency,
  };
}

export function sampleEpisode(rng: SeededRNG, kCandidates = 4, pRestricted = 0.2): ReferentialEpisode {
  const target = sampleTarget(rng, pRestricted);
  const candidates: TargetSample[] = [target];

  while (candidates.length < kCandidates) {
    const distractor = sampleTarget(rng, pRestricted);
    if (!sameSemanticAttrs(distractor.attrs, target.attrs)) {
      candidates.push(distractor);
    }
  }

  // Track true target through shuffle
  const indexed = candidates.map((c, idx) => ({ c, isTrue: idx === 0 }));
  rng.shuffle(indexed);
  const trueIndex = indexed.findIndex((item) => item.isTrue);
  return {
    target,
    candidates: indexed.map((item) => item.c),
    trueIndex,
  };
}

export interface DatasetSplits {
  train: ReferentialEpisode[];
  val: ReferentialEpisode[];
  test: ReferentialEpisode[];
}

export function generateDataset(
  seed: number,
  nTrain: number,
  nVal: number,
  nTest: number,
  kCandidates = 4,
  pRestricted = 0.2,
): DatasetSplits {
  const rng = new SeededRNG(seed);
  const train: ReferentialEpisode[] = [];
  const val: ReferentialEpisode[] = [];
  const test: ReferentialEpisode[] = [];

  for (let i = 0; i < nTrain; i++) train.push(sampleEpisode(rng, kCandidates, pRestricted));
  for (let i = 0; i < nVal; i++) val.push(sampleEpisode(rng, kCandidates, pRestricted));
  for (let i = 0; i < nTest; i++) test.push(sampleEpisode(rng, kCandidates, pRestricted));

  return { train, val, test };
}
