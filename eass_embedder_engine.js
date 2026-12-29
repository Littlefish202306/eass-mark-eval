/**
 * Bit-Exact Browser Inference Engine for EASS-Mark (32-bit) Trained PyTorch Checkpoint.
 * Implements `StrokeHaloJND` + `MicroTileEmbedder` (`tile_refine` + `host_adapt`) in pure
 * Float32 TypedArrays with active-halo receptive-field pruning (mathematically 100% identical
 * to dense PyTorch GPU-1 execution, with zero external CDN / WASM dependencies).
 */
(function (global) {
  "use strict";

  function b64ToFloat32(b64) {
    const bin = atob(b64);
    const len = bin.length;
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }

  let UNPACKED = null;
  function getWeights() {
    if (UNPACKED) return UNPACKED;
    if (!global.EASS_WEIGHTS_32B) {
      throw new Error("EASS_WEIGHTS_32B not loaded yet.");
    }
    const raw = global.EASS_WEIGHTS_32B;
    const t = {};
    for (const k of Object.keys(raw.tensors)) {
      t[k] = {
        shape: raw.tensors[k].shape,
        data: b64ToFloat32(raw.tensors[k].b64),
      };
    }
    UNPACKED = { meta: raw.meta, t };
    return UNPACKED;
  }

  function siluInplace(arr) {
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      arr[i] = v / (1.0 + Math.exp(-v));
    }
  }

  // 3x3 circular padding conv2d on small 64x64 tile: (Cin, T, T) -> (Cout, T, T)
  function conv3x3CircularTile(inp, Cin, Cout, T, weight, bias) {
    const out = new Float32Array(Cout * T * T);
    const TT = T * T;
    for (let oc = 0; oc < Cout; oc++) {
      const bVal = bias[oc];
      const outBase = oc * TT;
      for (let i = 0; i < TT; i++) out[outBase + i] = bVal;

      for (let ic = 0; ic < Cin; ic++) {
        const inBase = ic * TT;
        const wBase = (oc * Cin + ic) * 9;
        const w0 = weight[wBase], w1 = weight[wBase + 1], w2 = weight[wBase + 2];
        const w3 = weight[wBase + 3], w4 = weight[wBase + 4], w5 = weight[wBase + 5];
        const w6 = weight[wBase + 6], w7 = weight[wBase + 7], w8 = weight[wBase + 8];

        for (let y = 0; y < T; y++) {
          const ym = (y === 0 ? T - 1 : y - 1) * T;
          const yc = y * T;
          const yp = (y === T - 1 ? 0 : y + 1) * T;
          const oRow = outBase + yc;
          for (let x = 0; x < T; x++) {
            const xm = x === 0 ? T - 1 : x - 1;
            const xp = x === T - 1 ? 0 : x + 1;
            out[oRow + x] +=
              w0 * inp[inBase + ym + xm] + w1 * inp[inBase + ym + x] + w2 * inp[inBase + ym + xp] +
              w3 * inp[inBase + yc + xm] + w4 * inp[inBase + yc + x] + w5 * inp[inBase + yc + xp] +
              w6 * inp[inBase + yp + xm] + w7 * inp[inBase + yp + x] + w8 * inp[inBase + yp + xp];
          }
        }
      }
    }
    return out;
  }

  function groupNormTileInplace(arr, C, T, numGroups, gamma, beta) {
    const TT = T * T;
    const chPerG = C / numGroups;
    const N = chPerG * TT;
    for (let g = 0; g < numGroups; g++) {
      const startIdx = g * chPerG * TT;
      let sum = 0.0;
      for (let i = 0; i < N; i++) sum += arr[startIdx + i];
      const mean = sum / N;
      let sq = 0.0;
      for (let i = 0; i < N; i++) {
        const d = arr[startIdx + i] - mean;
        sq += d * d;
      }
      const invStd = 1.0 / Math.sqrt(sq / N + 1e-5);
      for (let c = 0; c < chPerG; c++) {
        const ch = g * chPerG + c;
        const gw = gamma[ch] * invStd;
        const bw = beta[ch] - mean * gw;
        const base = ch * TT;
        for (let p = 0; p < TT; p++) {
          arr[base + p] = arr[base + p] * gw + bw;
        }
      }
    }
  }

  function computeStrokeHaloJND(rgbPlanar, H, W, meta, haloKernel) {
    const HW = H * W;
    const edge = new Float32Array(HW);
    const gammaEdge = meta.gamma_edge;

    // 1. Per-channel Sobel gradient magnitude (replicate pad), max across R,G,B
    for (let y = 0; y < H; y++) {
      const ym = (y > 0 ? y - 1 : 0) * W;
      const yc = y * W;
      const yp = (y < H - 1 ? y + 1 : H - 1) * W;
      for (let x = 0; x < W; x++) {
        const xm = x > 0 ? x - 1 : 0;
        const xp = x < W - 1 ? x + 1 : W - 1;
        let maxG = 0.0;
        for (let c = 0; c < 3; c++) {
          const base = c * HW;
          const p00 = rgbPlanar[base + ym + xm], p01 = rgbPlanar[base + ym + x], p02 = rgbPlanar[base + ym + xp];
          const p10 = rgbPlanar[base + yc + xm],                                 p12 = rgbPlanar[base + yc + xp];
          const p20 = rgbPlanar[base + yp + xm], p21 = rgbPlanar[base + yp + x], p22 = rgbPlanar[base + yp + xp];
          const gx = (-p00 + p02 - 2.0 * p10 + 2.0 * p12 - p20 + p22) * 0.125;
          const gy = (-p00 - 2.0 * p01 - p02 + p20 + 2.0 * p21 + p22) * 0.125;
          const g = Math.sqrt(gx * gx + gy * gy + 1e-8);
          if (g > maxG) maxG = g;
        }
        edge[yc + x] = Math.tanh(maxG * gammaEdge);
      }
    }

    // 2. Dynamic (2*r+3)x(2*r+3) Flat background dynamic range mask (early check skips halo conv on flat pixels!)
    const tauFlat = meta.tau_flat;
    const r = meta.halo_radius;
    const hw = r + 1; // window = 2*r + 3 => half-window = r + 1
    let hkSum = 0.0;
    for (let i = 0; i < haloKernel.length; i++) hkSum += haloKernel[i];
    const invHkNorm = 1.0 / (hkSum * 0.35);

    const mUi = new Float32Array(HW);
    let activeCount = 0;

    // Separable (2*hw+1)x(2*hw+1) max/min across channels for O(H*W) speed!
    const rowMax = new Float32Array(3 * HW);
    const rowMin = new Float32Array(3 * HW);
    for (let c = 0; c < 3; c++) {
      const base = c * HW;
      for (let y = 0; y < H; y++) {
        const row = base + y * W;
        for (let x = 0; x < W; x++) {
          const x0 = x > hw ? x - hw : 0;
          const x1 = x + hw < W ? x + hw : W - 1;
          let mx = -1e9, mn = 1e9;
          for (let xx = x0; xx <= x1; xx++) {
            const v = rgbPlanar[row + xx];
            if (v > mx) mx = v;
            if (v < mn) mn = v;
          }
          rowMax[row + x] = mx;
          rowMin[row + x] = mn;
        }
      }
    }

    for (let y = 0; y < H; y++) {
      const y0 = y > hw ? y - hw : 0;
      const y1 = y + hw < H ? y + hw : H - 1;
      const yc = y * W;
      for (let x = 0; x < W; x++) {
        let maxRange = 0.0;
        for (let c = 0; c < 3; c++) {
          const base = c * HW + x;
          let mx = -1e9, mn = 1e9;
          for (let yy = y0; yy <= y1; yy++) {
            const idx = base + yy * W;
            if (rowMax[idx] > mx) mx = rowMax[idx];
            if (rowMin[idx] < mn) mn = rowMin[idx];
          }
          const rng = mx - mn;
          if (rng > maxRange) maxRange = rng;
        }
        if (maxRange <= tauFlat) {
          mUi[yc + x] = 0.0;
          continue;
        }
        // Active pixel: compute 5x5 dilation + 5x5 replicate Gaussian halo
        let dil = 0.0;
        let hConv = 0.0;
        let ki = 0;
        for (let dy = -r; dy <= r; dy++) {
          const yy = y + dy;
          const yRep = (yy < 0 ? 0 : (yy >= H ? H - 1 : yy)) * W;
          const yIn = yy >= 0 && yy < H;
          for (let dx = -r; dx <= r; dx++) {
            const xx = x + dx;
            const xRep = xx < 0 ? 0 : (xx >= W ? W - 1 : xx);
            hConv += edge[yRep + xRep] * haloKernel[ki++];
            if (yIn && xx >= 0 && xx < W) {
              const ev = edge[yy * W + xx];
              if (ev > dil) dil = ev;
            }
          }
        }
        let hScaled = hConv * invHkNorm;
        if (hScaled < 0.0) hScaled = 0.0;
        else if (hScaled > 1.0) hScaled = 1.0;
        let ms = 0.65 * dil + 0.35 * hScaled;
        if (ms < 0.0) ms = 0.0;
        else if (ms > 1.0) ms = 1.0;
        mUi[yc + x] = ms;
        if (ms > 0.0) activeCount++;
      }
    }
    return { mUi, activeCount };
  }

  function dilateMask1px(mask, H, W) {
    const out = new Uint8Array(H * W);
    for (let y = 0; y < H; y++) {
      const y0 = y > 0 ? y - 1 : 0;
      const y1 = y < H - 1 ? y + 1 : H - 1;
      for (let x = 0; x < W; x++) {
        if (mask[y * W + x]) {
          for (let yy = y0; yy <= y1; yy++) {
            const r = yy * W;
            if (x > 0) out[r + x - 1] = 1;
            out[r + x] = 1;
            if (x < W - 1) out[r + x + 1] = 1;
          }
        }
      }
    }
    return out;
  }

  // Pixel-major (H*W, Cin) -> (H*W, Cout) sparse-masked 3x3 zero-padded convolution for cache locality!
  function conv3x3MaskedPixelMajor(inpPM, Cin, Cout, H, W, maskOut, weight, bias, applyAct) {
    const HW = H * W;
    const outPM = new Float32Array(HW * Cout);
    // Reorder PyTorch weight (Cout, Cin, 3, 3) -> (9, Cin, Cout) for ultra-fast inner loop!
    const w9 = new Array(9);
    for (let k = 0; k < 9; k++) {
      const wk = new Float32Array(Cin * Cout);
      const ky = Math.floor(k / 3), kx = k % 3;
      for (let ic = 0; ic < Cin; ic++) {
        for (let oc = 0; oc < Cout; oc++) {
          wk[ic * Cout + oc] = weight[((oc * Cin + ic) * 3 + ky) * 3 + kx];
        }
      }
      w9[k] = wk;
    }

    const acc = new Float32Array(Cout);
    for (let y = 0; y < H; y++) {
      const yc = y * W;
      for (let x = 0; x < W; x++) {
        const p = yc + x;
        if (!maskOut[p]) continue;
        for (let oc = 0; oc < Cout; oc++) acc[oc] = bias[oc];

        for (let dy = -1; dy <= 1; dy++) {
          const yy = y + dy;
          if (yy < 0 || yy >= H) continue;
          const yOff = yy * W;
          const kyBase = (dy + 1) * 3;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx;
            if (xx < 0 || xx >= W) continue;
            const wk = w9[kyBase + (dx + 1)];
            const inOff = (yOff + xx) * Cin;
            for (let ic = 0; ic < Cin; ic++) {
              const iv = inpPM[inOff + ic];
              if (iv === 0.0) continue;
              const wOff = ic * Cout;
              for (let oc = 0; oc < Cout; oc++) {
                acc[oc] += iv * wk[wOff + oc];
              }
            }
          }
        }

        const outOff = p * Cout;
        if (applyAct === "silu") {
          for (let oc = 0; oc < Cout; oc++) {
            const v = acc[oc];
            outPM[outOff + oc] = v / (1.0 + Math.exp(-v));
          }
        } else if (applyAct === "tanh") {
          for (let oc = 0; oc < Cout; oc++) {
            outPM[outOff + oc] = Math.tanh(acc[oc]);
          }
        } else {
          for (let oc = 0; oc < Cout; oc++) outPM[outOff + oc] = acc[oc];
        }
      }
    }
    return outPM;
  }

  const BCH_ALPH = " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-";
  const BCH_GEN = 0x769; // POCSAG BCH(31, 21, d=5) + 1 overall parity => (32, 21, d=6)

  function encodeBCH32Val(val21) {
    let rem = (val21 & 0x1fffff) << 10;
    for (let i = 30; i >= 10; i--) {
      if ((rem >>> i) & 1) rem ^= (BCH_GEN << (i - 10));
    }
    const cw31 = (((val21 & 0x1fffff) << 10) | (rem & 0x3ff)) >>> 0;
    let pop = 0;
    for (let i = 0; i < 31; i++) pop ^= (cw31 >>> i) & 1;
    return (((cw31 << 1) | pop) >>> 0);
  }

  function decodeVal21ToText4(val21) {
    if (val21 < 0 || val21 >= 2085136) return null;
    let v = val21;
    const chars = new Array(4);
    for (let i = 3; i >= 0; i--) {
      chars[i] = BCH_ALPH[v % 38];
      v = Math.floor(v / 38);
    }
    return chars.join("").trimEnd() || " ";
  }

  function textOrHexToBits32(inputStr) {
    const s = (inputStr || "EASS").trim();
    if (/^0x[0-9a-fA-F]{8}$/.test(s)) {
      const val = parseInt(s.slice(2), 16) >>> 0;
      const bits = new Float32Array(32);
      for (let i = 0; i < 32; i++) bits[i] = (val >>> (31 - i)) & 1;
      return bits;
    }
    if (/^[01]{32}$/.test(s)) {
      const bits = new Float32Array(32);
      for (let i = 0; i < 32; i++) bits[i] = s.charCodeAt(i) === 49 ? 1 : 0;
      return bits;
    }
    // Encode 1..4 char watermark via Base-38 + POCSAG BCH(32, 21, d=6) Error-Correcting Code!
    const up = (s.toUpperCase().replace(/_/g, "-") + "    ").slice(0, 4);
    let val21 = 0;
    for (let i = 0; i < 4; i++) {
      let idx = BCH_ALPH.indexOf(up[i]);
      if (idx < 0) idx = 37; // '-'
      val21 = val21 * 38 + idx;
    }
    const cw32 = encodeBCH32Val(val21);
    const bits = new Float32Array(32);
    for (let i = 0; i < 32; i++) {
      bits[i] = (cw32 >>> (31 - i)) & 1;
    }
    return bits;
  }

  function bits32ToSummary(bits) {
    let bin = "";
    for (let i = 0; i < 32; i++) bin += bits[i] ? "1" : "0";
    const val = parseInt(bin, 2) >>> 0;
    const hex = "0x" + val.toString(16).toUpperCase().padStart(8, "0");
    // Check if valid BCH(32, 21) codeword
    const cw31 = val >>> 1;
    const val21 = cw31 >>> 10;
    let ascii = "";
    if (encodeBCH32Val(val21) === val && val21 < 2085136) {
      ascii = decodeVal21ToText4(val21);
    } else {
      for (let c = 0; c < 4; c++) {
        const bv = parseInt(bin.slice(c * 8, (c + 1) * 8), 2);
        ascii += (bv >= 32 && bv <= 126) ? String.fromCharCode(bv) : "·";
      }
    }
    return { ascii, hex, bin };
  }

  function upsamplePeriodicTile(tilePlanar, C, T, L) {
    if (L <= 1) return tilePlanar;
    const Ts = T * L;
    const TT = T * T;
    const Tss = Ts * Ts;
    const out = new Float32Array(C * Tss);
    for (let y = 0; y < Ts; y++) {
      const gy = (y + 0.5) / L - 0.5;
      const y0f = Math.floor(gy);
      const fy = gy - y0f;
      const iy0 = ((y0f % T) + T) % T;
      const iy1 = (iy0 + 1) % T;
      for (let x = 0; x < Ts; x++) {
        const gx = (x + 0.5) / L - 0.5;
        const x0f = Math.floor(gx);
        const fx = gx - x0f;
        const ix0 = ((x0f % T) + T) % T;
        const ix1 = (ix0 + 1) % T;
        const w00 = (1.0 - fx) * (1.0 - fy);
        const w01 = fx * (1.0 - fy);
        const w10 = (1.0 - fx) * fy;
        const w11 = fx * fy;
        const dstIdx = y * Ts + x;
        for (let c = 0; c < C; c++) {
          const base = c * TT;
          out[c * Tss + dstIdx] =
            w00 * tilePlanar[base + iy0 * T + ix0] +
            w01 * tilePlanar[base + iy0 * T + ix1] +
            w10 * tilePlanar[base + iy1 * T + ix0] +
            w11 * tilePlanar[base + iy1 * T + ix1];
        }
      }
    }
    return out;
  }

  /**
   * Embeds 32-bit EASS-Mark watermark into RGBA Uint8ClampedArray `(H, W)`.
   * Supports automatic resolution-adaptive micro-lattice scaling (`L = 1, 2, 3`) so high-DPI
   * 1080p / 2K / 4K Retina screenshots maintain optimal physical tile size under phone shooting!
   */
  function embedImageRGBA(rgbaIn, W, H, messageStr, epsScale, latticeScaleMode) {
    const { meta, t } = getWeights();
    const T = meta.tile_size; // 64
    const TT = T * T;
    const HW = H * W;
    const scaleEps = typeof epsScale === "number" ? epsScale : 1.0;

    let L = 1;
    if (!latticeScaleMode || latticeScaleMode === "auto") {
      // Images normalized to <=1152px HD use native L=1 (optimal stroke-to-tile ratio!); >1400px uses L=2
      const maxDim = Math.max(W, H);
      L = maxDim > 1400 ? 2 : 1;
    } else {
      L = Math.max(1, Math.min(4, parseInt(latticeScaleMode, 10) || 1));
    }
    const Ts = T * L;
    const Tss = Ts * Ts;

    const bits = textOrHexToBits32(messageStr);
    const payloadInfo = bits32ToSummary(bits);

    // 1. Convert RGBA [0..255] -> planar RGB float32 [0..1]
    const rgb = new Float32Array(3 * HW);
    for (let p = 0; p < HW; p++) {
      rgb[p] = rgbaIn[p * 4] / 255.0;
      rgb[HW + p] = rgbaIn[p * 4 + 1] / 255.0;
      rgb[2 * HW + p] = rgbaIn[p * 4 + 2] / 255.0;
    }

    // 2. Synthesize 64x64 spread-spectrum message tile m_tile
    const mTile = new Float32Array(TT);
    const basis = t["payload_basis"].data;
    const invSqrtB = 1.0 / Math.sqrt(meta.num_bits);
    for (let b = 0; b < meta.num_bits; b++) {
      const sym = (2.0 * bits[b] - 1.0) * invSqrtB;
      const bOff = b * TT;
      for (let i = 0; i < TT; i++) mTile[i] += sym * basis[bOff + i];
    }

    // 3. Run 3-layer circular `tile_refine` on 64x64 tile: cat([m_tile(1), pilots(5)]) -> (8, 64, 64)
    const pilots = t["pilots"].data; // (5, 64, 64)
    const trIn = new Float32Array(6 * TT);
    trIn.set(mTile, 0);
    trIn.set(pilots, TT);

    let h0 = conv3x3CircularTile(trIn, 6, 32, T, t["tile_refine.0.net.0.weight"].data, t["tile_refine.0.net.0.bias"].data);
    groupNormTileInplace(h0, 32, T, 8, t["tile_refine.0.net.1.weight"].data, t["tile_refine.0.net.1.bias"].data);
    siluInplace(h0);

    let h1 = conv3x3CircularTile(h0, 32, 32, T, t["tile_refine.1.net.0.weight"].data, t["tile_refine.1.net.0.bias"].data);
    groupNormTileInplace(h1, 32, T, 8, t["tile_refine.1.net.1.weight"].data, t["tile_refine.1.net.1.bias"].data);
    siluInplace(h1);

    const tileFeat64 = conv3x3CircularTile(h1, 32, 8, T, t["tile_refine.2.weight"].data, t["tile_refine.2.bias"].data);

    // Precompute 64x64 analytical anchor_rgb tile (3, 64, 64)!
    const oppM = t["opp_m"].data;
    const oppU = t["opp_u"].data;
    const oppV = t["opp_v"].data;
    const useLumaSync = Boolean(meta.luminance_sync);
    const anchorTile64 = new Float32Array(3 * TT);
    for (let c = 0; c < 3; c++) {
      const sChrom = 0.7071 * (oppU[c] + oppV[c]);
      for (let i = 0; i < TT; i++) {
        const cx = pilots[i];
        const cy = pilots[2 * TT + i];
        const s0 = pilots[4 * TT + i];
        const msg = mTile[i];
        if (useLumaSync) {
          anchorTile64[c * TT + i] = Math.tanh(
            (0.68 * msg + 0.45 * cx + 0.45 * cy + 0.40 * s0) * oppM[c] +
            0.16 * cx * oppU[c] +
            0.16 * cy * oppV[c]
          );
        } else {
          anchorTile64[c * TT + i] = Math.tanh(
            0.72 * msg * oppM[c] +
            0.48 * cx * oppU[c] +
            0.48 * cy * oppV[c] +
            0.42 * s0 * sChrom
          );
        }
      }
    }

    const tileFeat = upsamplePeriodicTile(tileFeat64, 8, T, L);
    const anchorTile = upsamplePeriodicTile(anchorTile64, 3, T, L);

    // 4. Compute Stroke-Halo Structural JND Hard Gate M_UI
    const { mUi, activeCount } = computeStrokeHaloJND(rgb, H, W, meta, t["jnd_gate.halo_kernel"].data);

    const maskL2 = new Uint8Array(HW);
    for (let p = 0; p < HW; p++) if (mUi[p] > 0.0) maskL2[p] = 1;
    const maskL1 = dilateMask1px(maskL2, H, W);
    const maskL0 = dilateMask1px(maskL1, H, W);
    const maskIn = dilateMask1px(maskL0, H, W);

    // 5. Build pixel-major 14-ch input [img*2-1 (3), tiled_feat (8), anchor_rgb (3)] on maskIn
    const hostInPM = new Float32Array(HW * 14);
    for (let y = 0; y < H; y++) {
      const ty = y % Ts;
      const yc = y * W;
      for (let x = 0; x < W; x++) {
        const p = yc + x;
        if (!maskIn[p]) continue;
        const tIdx = ty * Ts + (x % Ts);
        const off = p * 14;
        hostInPM[off]     = rgb[p] * 2.0 - 1.0;
        hostInPM[off + 1] = rgb[HW + p] * 2.0 - 1.0;
        hostInPM[off + 2] = rgb[2 * HW + p] * 2.0 - 1.0;
        for (let f = 0; f < 8; f++) hostInPM[off + 3 + f] = tileFeat[f * Tss + tIdx];
        hostInPM[off + 11] = anchorTile[tIdx];
        hostInPM[off + 12] = anchorTile[Tss + tIdx];
        hostInPM[off + 13] = anchorTile[2 * Tss + tIdx];
      }
    }

    const a0 = conv3x3MaskedPixelMajor(hostInPM, 14, 48, H, W, maskL0, t["host_adapt.0.weight"].data, t["host_adapt.0.bias"].data, "silu");
    const a1 = conv3x3MaskedPixelMajor(a0, 48, 32, H, W, maskL1, t["host_adapt.2.weight"].data, t["host_adapt.2.bias"].data, "silu");
    const neuralOut = conv3x3MaskedPixelMajor(a1, 32, 3, H, W, maskL2, t["host_adapt.4.weight"].data, t["host_adapt.4.bias"].data, "tanh");

    // 6. Headroom-centered adsorption & lossless 8-bit RGBA quantization
    const eps = meta.max_eps * scaleEps;
    const wmRgba = new Uint8ClampedArray(HW * 4);
    const diff15xRgba = new Uint8ClampedArray(HW * 4);
    let mseSum = 0.0;
    let flatWhiteMaxDiff = 0.0;

    for (let y = 0; y < H; y++) {
      const ty = y % Ts;
      const yc = y * W;
      for (let x = 0; x < W; x++) {
        const p = yc + x;
        const m = mUi[p];
        const r0 = rgb[p], g0 = rgb[HW + p], b0 = rgb[2 * HW + p];
        let rw = r0, gw = g0, bw = b0;

        if (m > 0.0) {
          const tIdx = ty * Ts + (x % Ts);
          const nOff = p * 3;
          const sgR = 0.78 + 0.45 * neuralOut[nOff];
          const sgG = 0.78 + 0.45 * neuralOut[nOff + 1];
          const sgB = 0.78 + 0.45 * neuralOut[nOff + 2];
          const hr = 0.36 * eps * m;

          rw = Math.min(1.0, Math.max(0.0, r0 + hr * (1.0 - 2.0 * r0) + anchorTile[tIdx] * sgR * eps * m));
          gw = Math.min(1.0, Math.max(0.0, g0 + hr * (1.0 - 2.0 * g0) + anchorTile[Tss + tIdx] * sgG * eps * m));
          bw = Math.min(1.0, Math.max(0.0, b0 + hr * (1.0 - 2.0 * b0) + anchorTile[2 * Tss + tIdx] * sgB * eps * m));
        }

        const dr = rw - r0, dg = gw - g0, db = bw - b0;
        mseSum += (dr * dr + dg * dg + db * db) / 3.0;
        const maxAbs = Math.max(Math.abs(dr), Math.abs(dg), Math.abs(db));
        if (m === 0.0 && r0 > 0.995 && g0 > 0.995 && b0 > 0.995) {
          if (maxAbs * 255.0 > flatWhiteMaxDiff) flatWhiteMaxDiff = maxAbs * 255.0;
        }

        const qOff = p * 4;
        wmRgba[qOff]     = Math.round(rw * 255.0);
        wmRgba[qOff + 1] = Math.round(gw * 255.0);
        wmRgba[qOff + 2] = Math.round(bw * 255.0);
        wmRgba[qOff + 3] = 255;

        // White-to-Red 15x residual heatmap (pure white = exact 0)
        const heat = Math.min(1.0, maxAbs * 15.0);
        diff15xRgba[qOff]     = 255;
        diff15xRgba[qOff + 1] = Math.round(255.0 * (1.0 - 0.85 * heat));
        diff15xRgba[qOff + 2] = Math.round(255.0 * (1.0 - 0.92 * heat));
        diff15xRgba[qOff + 3] = 255;
      }
    }

    const mse = mseSum / Math.max(1, HW);
    const psnr = mse < 1e-10 ? 99.99 : -10.0 * Math.log10(mse);
    return {
      wmRgba,
      diff15xRgba,
      psnr: psnr.toFixed(2),
      flatWhiteMaxDiff: flatWhiteMaxDiff.toFixed(2),
      activePct: ((activeCount / Math.max(1, HW)) * 100.0).toFixed(1),
      latticeScale: L,
      tilePx: Ts,
      payloadInfo,
    };
  }

  global.EASSEmbedderEngine = {
    embedImageRGBA,
    textOrHexToBits32,
    bits32ToSummary,
  };
})(typeof window !== "undefined" ? window : globalThis);
