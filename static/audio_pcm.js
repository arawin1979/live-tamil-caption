/**
 * Downsample Float32 audio frames to 16 kHz Int16 PCM using boxcar averaging (ADR 0001).
 */
export function downsampleToInt16(float32Buffer, inputRate, outputRate) {
  if (inputRate === outputRate) {
    const out = new Int16Array(float32Buffer.length);
    for (let i = 0; i < float32Buffer.length; i++) {
      const s = Math.max(-1, Math.min(1, float32Buffer[i]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return out;
  }

  const ratio = inputRate / outputRate;
  const newLength = Math.floor(float32Buffer.length / ratio);
  const out = new Int16Array(newLength);
  for (let i = 0; i < newLength; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(Math.floor((i + 1) * ratio), float32Buffer.length);
    let sum = 0;
    let count = 0;
    for (let j = start; j < end; j++) {
      sum += float32Buffer[j];
      count++;
    }
    const sample = Math.max(-1, Math.min(1, count > 0 ? sum / count : 0));
    out[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
  }
  return out;
}
