NI_INLINE float nc_bf(float x) { return float(bfloat(x)); }
NI_INLINE bfloat nc_relu2(float x) {
  const float v = nc_bf(16.0f * tanh(max(x, 0.0f) / 16.0f));
  return bfloat(v * v);
}

// qsa_select ranks unsigned keys. Indexer head weights can be negative.
NI_INLINE ushort nc_score_key(float v) {
  // Scale after summing the signed heads so exactly cancelling products remain tied.
  ushort bits = as_type<ushort>(bfloat(v * rsqrt(512.0f)));
  return bits ^ ((bits >> 15) ? 0xffffu : 0x8000u);
}

NI_INLINE void nc_project(device bfloat* out, uint i, float v, uint mode) {
  if (mode == 1) ((device float*)out)[i] = v;
  else if (mode == 2) out[i] = nc_relu2(nc_bf(v));
  else if (mode == 3) out[i] = bfloat(float(out[i]) + nc_bf(v));
  else if (mode == 4) ((device float*)out)[i] = nc_bf(v);
  else out[i] = bfloat(v);
}

constant float nc_e2m1[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, 0, -.5f, -1, -1.5f, -2, -3, -4, -6};
constant constexpr uint nc_packed = 4096 * 768 / 2;

NI_INLINE device const uchar* nc_plane(device const uchar* a, device const uchar* b, uint slot, uint cols) {
  device const uchar* expert = ((slot >> 28) ? b : a) + ulong(slot & 0x0fffffffu) * 16384ul;
  return expert + (cols == 768 ? 0 : nc_packed + nc_packed / 16);
}
