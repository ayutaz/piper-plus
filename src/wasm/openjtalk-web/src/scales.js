/**
 * Acceptance range of the synthesis scales (Issue #1084,
 * docs/spec/inference-input-contract.toml [scales]).
 *
 * Kept free of imports, as short-text.js is, so that `bin/piper-cli.js` (the
 * Node CLI, which installs only onnxruntime-node) checks its flags with the
 * same rule as `PiperPlus`. Not re-exported from index.js: the check runs
 * inside the public synthesis methods.
 */

/**
 * The range of each scale. `minInclusive` says whether `min` itself is
 * accepted; whether 0 is accepted may change, so it is set here only.
 * noise_scale and noise_w of 0 give deterministic inference; a length_scale
 * of 0 gives no audio.
 */
const SCALE_RANGES = Object.freeze({
  noiseScale: Object.freeze({
    name: "noise_scale",
    code: "noise-scale-out-of-range",
    min: 0,
    minInclusive: true,
    max: 5,
  }),
  lengthScale: Object.freeze({
    name: "length_scale",
    code: "length-scale-out-of-range",
    min: 0,
    minInclusive: false,
    max: 5,
  }),
  noiseW: Object.freeze({
    name: "noise_w",
    code: "noise-w-out-of-range",
    min: 0,
    minInclusive: true,
    max: 5,
  }),
});

const SCALE_ERROR_PREFIX = "piper-plus: scales: ";

function inRange(value, range) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return false; // NaN, ±Infinity and non-numbers
  }
  const aboveMin = range.minInclusive ? value >= range.min : value > range.min;
  return aboveMin && value <= range.max;
}

function describeValue(value) {
  return typeof value === "number" ? String(value) : (JSON.stringify(value) ?? String(value));
}

/**
 * Refuse a scale outside its range. Run it once on the values the caller
 * gave (after the config.json defaults are filled in), not on values the
 * runtime derives from them (the SSML `<prosody rate>` product, the
 * Strategy B short-text reduction).
 *
 * @param {{ noiseScale: number, lengthScale: number, noiseW: number }} scales
 * @returns {{ noiseScale: number, lengthScale: number, noiseW: number }} `scales`
 * @throws {RangeError} `piper-plus: scales: <code> (<name>=<value>, expected <range>)`
 */
export function validateScales(scales) {
  for (const [key, range] of Object.entries(SCALE_RANGES)) {
    const value = scales[key];
    if (!inRange(value, range)) {
      const expected = `${range.minInclusive ? "[" : "("}${range.min}, ${range.max}]`;
      throw new RangeError(
        `${SCALE_ERROR_PREFIX}${range.code} (${range.name}=${describeValue(value)}, expected ${expected})`
      );
    }
  }
  return scales;
}
