import test from 'node:test';
import assert from 'node:assert/strict';
import { SeededRNG } from './rng.ts';
import {
  buildVocabulary,
  encodeFeatures,
  formatSentence,
  generateDataset,
  sameSemanticAttrs,
  sampleEpisode,
} from './world.ts';

test('feature vector has 8 dims and exact semantic encoding', () => {
  const vec = encodeFeatures(
    { direction: 'E', distance: 'mid', object: 'vehicle', restricted: true },
    0.42,
  );
  assert.equal(vec.length, 8);
  // E is index 2 -> theta = 90 deg -> sin = 1, cos = 0
  assert.ok(Math.abs(vec[0] - 1) < 1e-12);
  assert.ok(Math.abs(vec[1] - 0) < 1e-12);
  assert.equal(vec[2], 0.5);
  assert.equal(vec[3], 0);
  assert.equal(vec[4], 1);
  assert.equal(vec[5], 0);
  assert.equal(vec[6], 1);
  assert.equal(vec[7], 0.42);
});

test('combinatorial vocabulary generates exactly 144 unique English sentences', () => {
  const vocab = buildVocabulary();
  assert.equal(vocab.length, 144);
  const uniqueSentences = new Set(vocab.map((v) => v.sentence));
  assert.equal(uniqueSentences.size, 144);

  const s1 = formatSentence({ direction: 'NW', distance: 'far', object: 'survivor', restricted: false });
  assert.equal(s1, 'The target is a survivor in the NW sector at far range.');

  const s2 = formatSentence({ direction: 'NW', distance: 'far', object: 'survivor', restricted: true });
  assert.equal(s2, 'The target is a survivor in the NW sector at far range. The area is restricted.');
});

test('referential episode distractors differ from target in at least one semantic attribute', () => {
  const rng = new SeededRNG(123);
  for (let i = 0; i < 200; i++) {
    const ep = sampleEpisode(rng, 4, 0.2);
    assert.equal(ep.candidates.length, 4);
    assert.ok(ep.trueIndex >= 0 && ep.trueIndex < 4);
    assert.ok(sameSemanticAttrs(ep.candidates[ep.trueIndex].attrs, ep.target.attrs));
    for (let k = 0; k < 4; k++) {
      if (k !== ep.trueIndex) {
        assert.equal(sameSemanticAttrs(ep.candidates[k].attrs, ep.target.attrs), false);
      }
    }
  }
});

test('generateDataset is deterministic for fixed seed', () => {
  const d1 = generateDataset(7, 20, 5, 5, 4, 0.2);
  const d2 = generateDataset(7, 20, 5, 5, 4, 0.2);
  assert.deepEqual(d1.train[0], d2.train[0]);
  assert.deepEqual(d1.test[4], d2.test[4]);
});
