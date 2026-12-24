/**
 * Shared 128-feature left/right wrist-relative hand encoder matching
 * ai/recognition/landmark_features.py exactly.
 */

const MAX_HANDS = 2;

export function normalizedHand(landmarks) {
  const wrist = landmarks[0];
  const points = landmarks.map((pt) => [pt.x - wrist.x, pt.y - wrist.y, pt.z - wrist.z]);
  let scale = 0;
  for (const [x, y, z] of points) {
    const dist = Math.hypot(x, y, z);
    if (dist > scale) scale = dist;
  }
  if (scale < 1e-8) scale = 1.0;
  const out = new Array(63);
  let k = 0;
  for (const [x, y, z] of points) {
    out[k++] = x / scale;
    out[k++] = y / scale;
    out[k++] = z / scale;
  }
  return out;
}

export function featuresForResult(result) {
  const handLandmarks = result?.landmarks || [];
  const handedness = result?.handedness || [];
  const slots = {};
  const count = Math.min(handLandmarks.length, MAX_HANDS);
  for (let index = 0; index < count; index += 1) {
    const hand = handLandmarks[index];
    if (!hand || hand.length < 21) continue;
    let side = 'unknown';
    if (index < handedness.length && handedness[index]?.length) {
      side = String(handedness[index][0].categoryName || 'unknown').toLowerCase();
    }
    if ((side !== 'left' && side !== 'right') || slots[side]) {
      side = !slots.right ? 'right' : 'left';
    }
    slots[side] = normalizedHand(hand);
  }
  if (!slots.left && !slots.right) {
    return { vector: null, detectedHands: 0 };
  }
  const vector = [];
  for (const side of ['left', 'right']) {
    const handFeatures = slots[side];
    if (handFeatures) {
      vector.push(...handFeatures, 1.0);
    } else {
      for (let i = 0; i < 63; i += 1) vector.push(0.0);
      vector.push(0.0);
    }
  }
  return { vector, detectedHands: count };
}
