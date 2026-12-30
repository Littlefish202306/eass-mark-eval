/**
 * Complete Browser Blind Spectral-Projective Synchronizer, Video Watermark Decoder,
 * and Top-Left Forensic HUD Annotated Video Exporter for EASS-Mark (32-bit).
 *
 * Combines:
 *  - ONNX Runtime Web (WASM SIMD) for `eass_whitener.onnx`, `eass_refiner.onnx`, `eass_extractor.onnx`
 *  - Bit-exact Float32 Radix-2 2D FFT reciprocal-lattice dual-peak estimator, closed-form
 *    anisotropic Jacobian recovery, projective keystone bilinear grid rectifier, and
 *    modulo-64 circular FFT cross-correlation phase & 180-deg sign disambiguation.
 */
(function (global) {
  "use strict";

  let sessionsPromise = null;
  let cachedHann256 = null;
  let cachedFs0Conj = null;

  // ---------------- 1D & 2D RADIX-2 COMPLEX FFT ----------------
  function fft1d(re, im, N, inverse) {
    let j = 0;
    for (let i = 1; i < N; i++) {
      let bit = N >> 1;
      while (j & bit) {
        j ^= bit;
        bit >>= 1;
      }
      j ^= bit;
      if (i < j) {
        let tr = re[i]; re[i] = re[j]; re[j] = tr;
        let ti = im[i]; im[i] = im[j]; im[j] = ti;
      }
    }
    const sign = inverse ? 1.0 : -1.0;
    for (let len = 2; len <= N; len <<= 1) {
      const half = len >> 1;
      const ang = (sign * 2.0 * Math.PI) / len;
      const wlenRe = Math.cos(ang);
      const wlenIm = Math.sin(ang);
      for (let i = 0; i < N; i += len) {
        let wRe = 1.0, wIm = 0.0;
        for (let k = 0; k < half; k++) {
          const uIdx = i + k;
          const vIdx = uIdx + half;
          const vr = re[vIdx] * wRe - im[vIdx] * wIm;
          const vi = re[vIdx] * wIm + im[vIdx] * wRe;
          re[vIdx] = re[uIdx] - vr;
          im[vIdx] = im[uIdx] - vi;
          re[uIdx] += vr;
          im[uIdx] += vi;
          const nwRe = wRe * wlenRe - wIm * wlenIm;
          wIm = wRe * wlenIm + wIm * wlenRe;
          wRe = nwRe;
        }
      }
    }
    if (inverse) {
      const invN = 1.0 / N;
      for (let i = 0; i < N; i++) {
        re[i] *= invN;
        im[i] *= invN;
      }
    }
  }

  function fft2d(reIn, imIn, N, inverse, ortho) {
    const NN = N * N;
    const re = new Float64Array(NN);
    const im = new Float64Array(NN);
    for (let i = 0; i < NN; i++) {
      re[i] = reIn[i];
      im[i] = imIn ? imIn[i] : 0.0;
    }
    const rowRe = new Float64Array(N);
    const rowIm = new Float64Array(N);

    for (let y = 0; y < N; y++) {
      const off = y * N;
      for (let x = 0; x < N; x++) {
        rowRe[x] = re[off + x];
        rowIm[x] = im[off + x];
      }
      fft1d(rowRe, rowIm, N, inverse);
      for (let x = 0; x < N; x++) {
        re[off + x] = rowRe[x];
        im[off + x] = rowIm[x];
      }
    }
    for (let x = 0; x < N; x++) {
      for (let y = 0; y < N; y++) {
        const idx = y * N + x;
        rowRe[y] = re[idx];
        rowIm[y] = im[idx];
      }
      fft1d(rowRe, rowIm, N, inverse);
      for (let y = 0; y < N; y++) {
        const idx = y * N + x;
        re[idx] = rowRe[y];
        im[idx] = rowIm[y];
      }
    }
    if (ortho && !inverse) {
      const scale = 1.0 / N; // 1/sqrt(N) per axis => 1/N in 2D
      for (let i = 0; i < NN; i++) {
        re[i] *= scale;
        im[i] *= scale;
      }
    }
    return { re, im };
  }

  function fftshift2dPower(re, im, N) {
    const half = N >> 1;
    const power = new Float64Array(N * N);
    for (let y = 0; y < N; y++) {
      const sy = (y + half) % N;
      for (let x = 0; x < N; x++) {
        const sx = (x + half) % N;
        const idx = y * N + x;
        power[sy * N + sx] = re[idx] * re[idx] + im[idx] * im[idx];
      }
    }
    return power;
  }

  function getHann256() {
    if (cachedHann256) return cachedHann256;
    const H = 256;
    const w1 = new Float64Array(H);
    for (let i = 0; i < H; i++) w1[i] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / H));
    cachedHann256 = new Float64Array(H * H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < H; x++) cachedHann256[y * H + x] = w1[y] * w1[x];
    }
    return cachedHann256;
  }

  function getPilotS0FFTConj() {
    if (cachedFs0Conj) return cachedFs0Conj;
    // Unpack S_0 (channel 4 of `pilots` in EASS_WEIGHTS_32B, shape [1, 5, 64, 64])
    const bin = atob(global.EASS_WEIGHTS_32B.tensors["pilots"].b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const allPilots = new Float32Array(bytes.buffer);
    const s0 = allPilots.subarray(4 * 4096, 5 * 4096);
    const f = fft2d(s0, null, 64, false, false);
    for (let i = 0; i < 4096; i++) f.im[i] = -f.im[i]; // complex conjugate
    cachedFs0Conj = f;
    return cachedFs0Conj;
  }

  // ---------------- STEP 2: RECIPROCAL-LATTICE 2D PEAK ESTIMATOR ----------------
  function estimatePeakFreq2D(sig256) {
    const N = 256, half = 128;
    const hann = getHann256();
    const windowed = new Float64Array(N * N);
    for (let i = 0; i < N * N; i++) windowed[i] = sig256[i] * hann[i];

    const { re, im } = fft2d(windowed, null, N, false, true);
    const power = fftshift2dPower(re, im, N);

    let maxMasked = -1.0;
    let maxIdx = 0;
    let sumMasked = 0.0;

    for (let y = 0; y < N; y++) {
      const yy = y - half;
      for (let x = 0; x < N; x++) {
        const xx = x - half;
        const hp = (yy > 0) || (yy === 0 && xx > 0);
        if (!hp) continue;
        const rad = Math.sqrt(xx * xx + yy * yy);
        if (rad < 2.5 || rad > 68.0) continue;
        const p = power[y * N + x];
        sumMasked += p;
        if (p > maxMasked) {
          maxMasked = p;
          maxIdx = y * N + x;
        }
      }
    }
    const meanMasked = sumMasked / (N * N);
    const peakSnr = maxMasked / (meanMasked + 1e-8);
    const pyInt = Math.floor(maxIdx / N);
    const pxInt = maxIdx % N;

    // 5x5 local neighborhood sub-bin soft-argmax (temp = 14.0)
    const locP = new Float64Array(25);
    const locX = new Float64Array(25);
    const locY = new Float64Array(25);
    let locMax = 0.0;
    let k = 0;
    for (let oy = -2; oy <= 2; oy++) {
      const ny = Math.max(0, Math.min(N - 1, pyInt + oy));
      for (let ox = -2; ox <= 2; ox++) {
        const nx = Math.max(0, Math.min(N - 1, pxInt + ox));
        const pv = power[ny * N + nx];
        locP[k] = pv;
        locX[k] = (nx - half) / N;
        locY[k] = (ny - half) / N;
        if (pv > locMax) locMax = pv;
        k++;
      }
    }
    let wSum = 0.0;
    const w25 = new Float64Array(25);
    for (let i = 0; i < 25; i++) {
      // Shift by -14 for numerical stability (mathematically identical softmax)
      w25[i] = Math.exp((locP[i] / (locMax + 1e-8)) * 14.0 - 14.0);
      wSum += w25[i];
    }
    let fu = 0.0, fv = 0.0;
    for (let i = 0; i < 25; i++) {
      const wi = w25[i] / wSum;
      fu += wi * locX[i];
      fv += wi * locY[i];
    }
    return { fu, fv, peakSnr, power };
  }

  // ---------------- PROJECTIVE BILINEAR GRID RECTIFIER ----------------
  function warpCamToLattice(featPlanar, C, J, ks, phaseUv) {
    const N = 256;
    const NN = N * N;
    const out = new Float32Array(C * NN);

    const a = J[0][0] + 1e-6, b = J[0][1];
    const c = J[1][0], d = J[1][1] + 1e-6;
    const det = a * d - b * c;
    const invDet = Math.abs(det) > 1e-12 ? 1.0 / det : 1.0;
    const j00 = d * invDet,  j01 = -b * invDet;
    const j10 = -c * invDet, j11 = a * invDet;

    const kxScale = (2.0 * ks[0]) / N;
    const kyScale = (2.0 * ks[1]) / N;
    const phU = phaseUv[0], phV = phaseUv[1];

    for (let yl = 0; yl < N; yl++) {
      const dvS = (yl - 128.0) + phV;
      const rowOff = yl * N;
      for (let xl = 0; xl < N; xl++) {
        const duS = (xl - 128.0) + phU;
        const duP = j00 * duS + j01 * dvS;
        const dvP = j10 * duS + j11 * dvS;

        const denomRaw = 1.0 - (kxScale * duP + kyScale * dvP);
        const denom = denomRaw < 0.45 ? 0.45 : (denomRaw > 2.2 ? 2.2 : denomRaw);
        const invDenom = 1.0 / denom;

        // align_corners=True: grid_x = du_c / 127.5 => src_x = ((grid_x + 1)*0.5)*255 = du_c + 127.5
        const sx = duP * invDenom + 127.5;
        const sy = dvP * invDenom + 127.5;

        if (sx <= -1.0 || sx >= 256.0 || sy <= -1.0 || sy >= 256.0) continue;
        const ix0 = Math.floor(sx), iy0 = Math.floor(sy);
        const fx = sx - ix0, fy = sy - iy0;
        const ix1 = ix0 + 1, iy1 = iy0 + 1;

        const w00 = (1.0 - fx) * (1.0 - fy);
        const w01 = fx * (1.0 - fy);
        const w10 = (1.0 - fx) * fy;
        const w11 = fx * fy;

        const v0y = iy0 >= 0 && iy0 < N;
        const v1y = iy1 >= 0 && iy1 < N;
        const v0x = ix0 >= 0 && ix0 < N;
        const v1x = ix1 >= 0 && ix1 < N;

        const pDst = rowOff + xl;
        for (let ch = 0; ch < C; ch++) {
          const base = ch * NN;
          let val = 0.0;
          if (v0y && v0x) val += w00 * featPlanar[base + iy0 * N + ix0];
          if (v0y && v1x) val += w01 * featPlanar[base + iy0 * N + ix1];
          if (v1y && v0x) val += w10 * featPlanar[base + iy1 * N + ix0];
          if (v1y && v1x) val += w11 * featPlanar[base + iy1 * N + ix1];
          out[base + pDst] = val;
        }
      }
    }
    return out;
  }

  // ---------------- STEP 3: MOD-64 FOLDED CIRCULAR FFT PHASE & SIGN LOCK ----------------
  function circularPilotPhaseAndSign(hatS0, Jcand, ks) {
    const T = 64, TT = 4096, N = 256;
    const fs0Conj = getPilotS0FFTConj();

    function evalSign(sign) {
      const Js = [
        [sign * Jcand[0][0], sign * Jcand[0][1]],
        [sign * Jcand[1][0], sign * Jcand[1][1]],
      ];
      const kss = [sign * ks[0], sign * ks[1]];
      const rectP = warpCamToLattice(hatS0, 1, Js, kss, [0.0, 0.0]);

      const folded = new Float64Array(TT);
      for (let ty = 0; ty < 4; ty++) {
        for (let v = 0; v < T; v++) {
          const yOff = (ty * T + v) * N;
          const fRow = v * T;
          for (let tx = 0; tx < 4; tx++) {
            const xBase = tx * T;
            for (let u = 0; u < T; u++) {
              folded[fRow + u] += rectP[yOff + xBase + u] * 0.0625; // / 16
            }
          }
        }
      }
      let fMean = 0.0;
      for (let i = 0; i < TT; i++) fMean += folded[i];
      fMean /= TT;
      for (let i = 0; i < TT; i++) folded[i] -= fMean;

      const fFold = fft2d(folded, null, T, false, false);
      const prodRe = new Float64Array(TT);
      const prodIm = new Float64Array(TT);
      for (let i = 0; i < TT; i++) {
        prodRe[i] = fFold.re[i] * fs0Conj.re[i] - fFold.im[i] * fs0Conj.im[i];
        prodIm[i] = fFold.re[i] * fs0Conj.im[i] + fFold.im[i] * fs0Conj.re[i];
      }
      const corr = fft2d(prodRe, prodIm, T, true, false).re;

      let peakVal = -1e18, peakIdx = 0, cSum = 0.0;
      for (let i = 0; i < TT; i++) {
        const cv = corr[i];
        cSum += cv;
        if (cv > peakVal) {
          peakVal = cv;
          peakIdx = i;
        }
      }
      const cMean = cSum / TT;
      let cVar = 0.0;
      for (let i = 0; i < TT; i++) {
        const d = corr[i] - cMean;
        cVar += d * d;
      }
      const cStd = Math.sqrt(cVar / (TT - 1)); // PyTorch `.std()` uses Bessel correction (N - 1)
      const zScore = (peakVal - cMean) / (cStd + 1e-6);
      return { Js, kss, peakIdx, zScore };
    }

    const pos = evalSign(1.0);
    const neg = evalSign(-1.0);
    const win = neg.zScore > pos.zScore ? neg : pos;

    const dy = Math.floor(win.peakIdx / T);
    const dx = win.peakIdx % T;
    const dxC = (((dx + 32.0) % 64.0) + 64.0) % 64.0 - 32.0;
    const dyC = (((dy + 32.0) % 64.0) + 64.0) % 64.0 - 32.0;

    return {
      J: win.Js,
      ks: win.kss,
      phaseUv: [dxC, dyC],
      zSync: win.zScore,
    };
  }

  const ENGINE_VERSION = "20261230v3";
  let glHdrCtxState = null;

  // ---------------- ONNX SESSION LOADER ----------------
  async function initSessions(ortLib, modelDirPrefix) {
    if (sessionsPromise) return sessionsPromise;
    const ort = ortLib || global.ort;
    if (!ort) throw new Error("ONNX Runtime Web (`ort`) not loaded.");

    let basePrefix = modelDirPrefix;
    if (!basePrefix) {
      if (global.location && global.location.href) {
        basePrefix = new URL("./", global.location.href).href;
      } else {
        basePrefix = "./";
      }
    }
    if (!basePrefix.endsWith("/")) basePrefix += "/";
    const qSuffix = /^https?:/i.test(basePrefix) ? `?v=${ENGINE_VERSION}` : "";

    if (ort.env && ort.env.wasm) {
      ort.env.wasm.numThreads = 1; // Works cleanly on GitHub Pages without COOP/COEP headers!
      ort.env.wasm.wasmPaths = basePrefix;
    }
    const opts = { executionProviders: ["wasm"] };
    sessionsPromise = Promise.all([
      ort.InferenceSession.create(basePrefix + "eass_whitener.onnx" + qSuffix, opts),
      ort.InferenceSession.create(basePrefix + "eass_refiner.onnx" + qSuffix, opts),
      ort.InferenceSession.create(basePrefix + "eass_extractor.onnx" + qSuffix, opts),
    ]).then(([sW, sR, sE]) => ({ ort, sW, sR, sE }));
    return sessionsPromise;
  }

  /**
   * Decodes a single 256x256 planar RGB float32 crop `rgb256` (shape 3*256*256 in [0,1]).
   */
  async function decodeCrop256(rgb256, ortLib, modelDirPrefix) {
    const { ort, sW, sR, sE } = await initSessions(ortLib, modelDirPrefix);
    const NN = 256 * 256;

    // 1. 3-Scale Residual Pre-Whitener U-Net
    const tCap = new ort.Tensor("float32", rgb256, [1, 3, 256, 256]);
    const outW = await sW.run({ img_cap: tCap });
    const carriers = outW.carriers.data; // Float32Array(3 * 256 * 256)

    const hatCx = carriers.subarray(0, NN);
    const hatCy = carriers.subarray(NN, 2 * NN);
    const hatS0 = carriers.subarray(2 * NN, 3 * NN);

    // 2. Reciprocal-Lattice Dual-Peak Closed-Form Jacobian
    const px = estimatePeakFreq2D(hatCx);
    const py = estimatePeakFreq2D(hatCy);

    const r1 = [16.0 * px.fu, 16.0 * px.fv];
    let r2 = [12.8 * py.fu, 12.8 * py.fv];
    if (r1[0] * r2[1] - r1[1] * r2[0] < 0.0) {
      r2 = [-r2[0], -r2[1]];
    }
    let Jcoarse = [r1, r2];
    if (Math.abs(Jcoarse[0][0] * Jcoarse[1][1] - Jcoarse[0][1] * Jcoarse[1][0]) < 0.04) {
      Jcoarse = [[1.0, 0.0], [0.0, 1.0]];
    }

    // 3. Coarse 180-deg Sign + Mod-64 Phase Lock -> Keystone CNN Refinement -> Fine Phase Lock
    const coarseLock = circularPilotPhaseAndSign(hatS0, Jcoarse, [0.0, 0.0]);
    const carriersCoarse = warpCamToLattice(carriers, 3, coarseLock.J, [0.0, 0.0], coarseLock.phaseUv);

    const tCoarse = new ort.Tensor("float32", carriersCoarse, [1, 3, 256, 256]);
    const outR = await sR.run({ carriers_coarse: tCoarse });
    const dJ = outR.dJ.data; // [4]
    const ksRaw = outR.ks.data; // [2]

    const Jest0 = [
      [coarseLock.J[0][0] + dJ[0], coarseLock.J[0][1] + dJ[1]],
      [coarseLock.J[1][0] + dJ[2], coarseLock.J[1][1] + dJ[3]],
    ];
    const fineLock = circularPilotPhaseAndSign(hatS0, Jest0, [ksRaw[0], ksRaw[1]]);

    // 4. Warp [img_cap(3), carriers(3), ones(1)] into canonical 64x64 lattice & run Stroke-Stripping U-Net
    const packed = new Float32Array(7 * NN);
    packed.set(rgb256, 0);
    packed.set(carriers, 3 * NN);
    packed.fill(1.0, 6 * NN, 7 * NN);

    const rectAll = warpCamToLattice(packed, 7, fineLock.J, fineLock.ks, fineLock.phaseUv);
    const imgRect = rectAll.slice(0, 3 * NN);
    const carRect = rectAll.slice(3 * NN, 6 * NN);
    const valRect = rectAll.slice(6 * NN, 7 * NN);

    const outE = await sE.run({
      img_rect: new ort.Tensor("float32", imgRect, [1, 3, 256, 256]),
      carriers_rect: new ort.Tensor("float32", carRect, [1, 3, 256, 256]),
      valid_rect: new ort.Tensor("float32", valRect, [1, 1, 256, 256]),
    });

    const logits = Float32Array.from(outE.logits.data);
    let absMargin = 0.0;
    for (let i = 0; i < 32; i++) absMargin += Math.abs(logits[i]);
    absMargin /= 32.0;

    const snrPeak = 0.5 * (px.peakSnr + py.peakSnr);
    const lockScore = fineLock.zSync + 0.55 * absMargin + 0.35 * Math.log1p(Math.max(0.0, snrPeak));

    // Build 80x80 center 2D reciprocal spectrum thumbnail [88..168, 88..168] for visual diagnostic HUD
    const spec80 = new Float32Array(80 * 80);
    let spMin = 1e18, spMax = -1e18;
    for (let y = 0; y < 80; y++) {
      const sy = (y + 88) * 256;
      for (let x = 0; x < 80; x++) {
        const v = Math.log1p(px.power[sy + (x + 88)] + py.power[sy + (x + 88)]);
        spec80[y * 80 + x] = v;
        if (v < spMin) spMin = v;
        if (v > spMax) spMax = v;
      }
    }
    const specRgba80 = new Uint8ClampedArray(80 * 80 * 4);
    for (let i = 0; i < 6400; i++) {
      const t = (spec80[i] - spMin) / (spMax - spMin + 1e-6);
      // Magma-like colormap
      specRgba80[i * 4]     = Math.round(255 * Math.min(1.0, Math.pow(t, 0.75) * 1.15));
      specRgba80[i * 4 + 1] = Math.round(255 * Math.pow(t, 1.85));
      specRgba80[i * 4 + 2] = Math.round(255 * (0.22 * Math.sin(Math.PI * t) + Math.pow(t, 2.8)));
      specRgba80[i * 4 + 3] = 255;
    }

    const rectRgba256 = new Uint8ClampedArray(NN * 4);
    for (let p = 0; p < NN; p++) {
      rectRgba256[p * 4]     = Math.round(Math.min(1.0, Math.max(0.0, imgRect[p])) * 255.0);
      rectRgba256[p * 4 + 1] = Math.round(Math.min(1.0, Math.max(0.0, imgRect[NN + p])) * 255.0);
      rectRgba256[p * 4 + 2] = Math.round(Math.min(1.0, Math.max(0.0, imgRect[2 * NN + p])) * 255.0);
      rectRgba256[p * 4 + 3] = 255;
    }

    return {
      logits,
      absMargin,
      zSync: fineLock.zSync,
      snrPeak,
      lockScore,
      J: fineLock.J,
      ks: fineLock.ks,
      phaseUv: fineLock.phaseUv,
      specRgba80,
      rectRgba256,
    };
  }

  /**
   * Extracts a 256x256 RGB planar Float32 crop from an HTMLVideoElement or HTMLCanvasElement
   * scaled so the frame's short side equals `shortSide` (covering both close-up phone recordings
   * AND full-screen desktop screen recordings!).
   */
  function findBestTextCenters(sourceEl, srcW, srcH, tmpCanvas) {
    // Fast 160x120 gradient scan (<2ms) to locate stroke-rich regions (including right-pane non-fullscreen browser recordings!)
    const tw = 160, th = 120;
    const c = tmpCanvas || document.createElement("canvas");
    c.width = tw;
    c.height = th;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(sourceEl, 0, 0, srcW, srcH, 0, 0, tw, th);
    const d = ctx.getImageData(0, 0, tw, th).data;
    const gray = new Float32Array(tw * th);
    for (let i = 0; i < tw * th; i++) {
      gray[i] = (0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2]) / 255.0;
    }

    // Dense 5x4 20-region interior grid: avoids fx=0.50 two-column white gutters while covering fy=0.38 upper-middle code panes!
    const fxVals = [0.26, 0.40, 0.54, 0.66, 0.78];
    const fyVals = [0.25, 0.38, 0.54, 0.72];
    const rNames = ["T", "UM", "LM", "B"];
    const cNames = ["L", "CL", "CR", "MR", "R"];
    const gridPts = [];
    for (let ri = 0; ri < fyVals.length; ri++) {
      for (let ci = 0; ci < fxVals.length; ci++) {
        gridPts.push({ fx: fxVals[ci], fy: fyVals[ri], tag: `${rNames[ri]}${cNames[ci]}` });
      }
    }
    for (const cand of gridPts) {
      const cx = Math.round(cand.fx * tw);
      const cy = Math.round(cand.fy * th);
      const rx = 21, ry = 17;
      let activeCnt = 0, cnt = 0;
      for (let y = Math.max(1, cy - ry); y < Math.min(th - 1, cy + ry); y++) {
        for (let x = Math.max(1, cx - rx); x < Math.min(tw - 1, cx + rx); x++) {
          const gx = Math.abs(gray[y * tw + x + 1] - gray[y * tw + x - 1]);
          const gy = Math.abs(gray[(y + 1) * tw + x] - gray[(y - 1) * tw + x]);
          if (gx + gy > 0.042) activeCnt++;
          cnt++;
        }
      }
      cand.score = activeCnt / Math.max(1, cnt);
    }
    gridPts.sort((a, b) => b.score - a.score);

    // Greedily pick top-4 spatially separated stroke-dense regions (L1 distance >= 0.19)
    const chosen = [];
    for (const cand of gridPts) {
      if (chosen.every(c => Math.abs(cand.fx - c.fx) + Math.abs(cand.fy - c.fy) >= 0.19)) {
        chosen.push(cand);
        if (chosen.length >= 4) break;
      }
    }
    for (const cand of gridPts) {
      if (chosen.length >= 4) break;
      if (!chosen.includes(cand)) chosen.push(cand);
    }
    return chosen;
  }

  /**
   * Self-validating WebGL2 RGBA16F Float HDR Video Crop Sampler:
   * Preserves >1.0 EDR highlights and 10-bit fractional precision on iPhone HLG / Dolby Vision `.MOV`
   * videos before falling back to wide-gamut Canvas 2D when WebGL2 float FBOs are unavailable.
   */
  function getOrInitWebGL2FloatSampler() {
    if (glHdrCtxState !== null) return glHdrCtxState;
    if (typeof document === "undefined" || !document.createElement) {
      glHdrCtxState = false;
      return false;
    }
    try {
      const glCanvas = document.createElement("canvas");
      glCanvas.width = 256;
      glCanvas.height = 256;
      const gl = glCanvas.getContext("webgl2", {
        alpha: false,
        antialias: false,
        depth: false,
        stencil: false,
        premultipliedAlpha: false,
        preserveDrawingBuffer: true,
      });
      if (!gl) { glHdrCtxState = false; return false; }
      const extFloat = gl.getExtension("EXT_color_buffer_float");
      if (!extFloat) { glHdrCtxState = false; return false; }

      const vsSrc = `#version 300 es
        in vec2 a_pos;
        uniform vec4 u_crop; // (sx/W, sy/H, cw/W, ch/H)
        uniform float u_flipY;
        out vec2 v_uv;
        void main() {
          vec2 u01 = a_pos * 0.5 + 0.5;
          float vy = u_flipY > 0.5 ? (1.0 - u01.y) : u01.y;
          v_uv = vec2(u_crop.x + u01.x * u_crop.z, u_crop.y + vy * u_crop.w);
          gl_Position = vec4(a_pos, 0.0, 1.0);
        }`;
      const fsSrc = `#version 300 es
        precision highp float;
        uniform sampler2D u_tex;
        in vec2 v_uv;
        out vec4 outColor;
        void main() {
          outColor = texture(u_tex, clamp(v_uv, vec2(0.0), vec2(1.0)));
        }`;
      function compileSh(type, src) {
        const sh = gl.createShader(type);
        gl.shaderSource(sh, src);
        gl.compileShader(sh);
        if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
        return sh;
      }
      const prog = gl.createProgram();
      gl.attachShader(prog, compileSh(gl.VERTEX_SHADER, vsSrc));
      gl.attachShader(prog, compileSh(gl.FRAGMENT_SHADER, fsSrc));
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error("GL link failed");

      const quadBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const locPos = gl.getAttribLocation(prog, "a_pos");
      gl.enableVertexAttribArray(locPos);
      gl.vertexAttribPointer(locPos, 2, gl.FLOAT, false, 0, 0);

      // Float16 FBO target (256x256) for unclamped gl.readPixels(..., gl.FLOAT)
      const fboTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, fboTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, 256, 256, 0, gl.RGBA, gl.HALF_FLOAT, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      const fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, fboTex, 0);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
        glHdrCtxState = false;
        return false;
      }

      const srcTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, srcTex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

      const uCrop = gl.getUniformLocation(prog, "u_crop");
      const uFlipY = gl.getUniformLocation(prog, "u_flipY");
      const uTex = gl.getUniformLocation(prog, "u_tex");
      const readBuf = new Float32Array(256 * 256 * 4);

      // Self-test orientation on a 4x4 synthetic canvas (top=Red, bottom=Blue)
      const tst = document.createElement("canvas");
      tst.width = 4; tst.height = 4;
      const tctx = tst.getContext("2d");
      tctx.fillStyle = "#ff0000"; tctx.fillRect(0, 0, 4, 2);
      tctx.fillStyle = "#0000ff"; tctx.fillRect(0, 2, 4, 2);

      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.bindTexture(gl.TEXTURE_2D, srcTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, tst);

      let chosenFlipY = 0.0;
      let valid = false;
      for (const candFlip of [0.0, 1.0]) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        gl.viewport(0, 0, 256, 256);
        gl.useProgram(prog);
        gl.bindVertexArray(vao);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, srcTex);
        gl.uniform1i(uTex, 0);
        gl.uniform4f(uCrop, 0.0, 0.0, 1.0, 1.0);
        gl.uniform1f(uFlipY, candFlip);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        gl.readPixels(0, 0, 256, 256, gl.RGBA, gl.FLOAT, readBuf);
        // Row 10 (top) must be Red (R>0.8, B<0.2) and Row 245 (bottom) must be Blue (B>0.8, R<0.2)
        const topIdx = (10 * 256 + 128) * 4;
        const botIdx = (245 * 256 + 128) * 4;
        if (readBuf[topIdx] > 0.8 && readBuf[topIdx + 2] < 0.2 && readBuf[botIdx + 2] > 0.8 && readBuf[botIdx] < 0.2) {
          chosenFlipY = candFlip;
          valid = true;
          break;
        }
      }
      if (!valid) { glHdrCtxState = false; return false; }

      glHdrCtxState = { gl, prog, vao, fbo, srcTex, uCrop, uFlipY, uTex, readBuf, flipY: chosenFlipY, lastUploadedSource: null };
      return glHdrCtxState;
    } catch (e) {
      glHdrCtxState = false;
      return false;
    }
  }

  /**
   * Explicitly uploads the current decoded video frame (or canvas/image) into the WebGL2 RGBA16F
   * float texture ONCE per seek timestamp so all multi-scale crops sample the exact same frozen
   * 16-bit float frame without repeated VideoFrame GPU transfers or highlight clipping!
   */
  function uploadSourceToFloatSampler(sourceEl) {
    const st = getOrInitWebGL2FloatSampler();
    if (!st || !sourceEl || sourceEl._rgba) return false;
    try {
      const { gl, srcTex } = st;
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.bindTexture(gl.TEXTURE_2D, srcTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, sourceEl);
      st.lastUploadedSource = sourceEl;
      return true;
    } catch (e) {
      st.lastUploadedSource = null;
      return false;
    }
  }

  function grabScaledCenterCrop256(sourceEl, srcW, srcH, shortSide, offCanvas, applyWhiteBalance, centerFrac) {
    const fx = centerFrac ? centerFrac[0] : 0.5;
    const fy = centerFrac ? centerFrac[1] : 0.5;

    let cropSrcW = 256.0, cropSrcH = 256.0;
    if (shortSide === "native_center") {
      cropSrcW = Math.min(256, srcW);
      cropSrcH = Math.min(256, srcH);
    } else if (shortSide === "native_0.65x") {
      cropSrcW = Math.min(394, srcW);
      cropSrcH = Math.min(394, srcH);
    } else {
      const scale = shortSide / Math.min(srcW, srcH);
      cropSrcW = Math.min(srcW, 256.0 / scale);
      cropSrcH = Math.min(srcH, 256.0 / scale);
    }

    const sx = Math.max(0, Math.min(srcW - cropSrcW, fx * srcW - cropSrcW * 0.5));
    const sy = Math.max(0, Math.min(srcH - cropSrcH, fy * srcH - cropSrcH * 0.5));
    const NN = 256 * 256;
    const rgb = new Float32Array(3 * NN);

    let usedFloatGl = false;
    const st = (!sourceEl || sourceEl._rgba) ? false : getOrInitWebGL2FloatSampler();
    if (st) {
      try {
        const { gl, prog, vao, fbo, srcTex, uCrop, uFlipY, uTex, readBuf, flipY } = st;
        if (st.lastUploadedSource !== sourceEl) {
          gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
          gl.bindTexture(gl.TEXTURE_2D, srcTex);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, sourceEl);
        }
        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        gl.viewport(0, 0, 256, 256);
        gl.useProgram(prog);
        gl.bindVertexArray(vao);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, srcTex);
        gl.uniform1i(uTex, 0);
        gl.uniform4f(uCrop, sx / srcW, sy / srcH, cropSrcW / srcW, cropSrcH / srcH);
        gl.uniform1f(uFlipY, flipY);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        gl.readPixels(0, 0, 256, 256, gl.RGBA, gl.FLOAT, readBuf);

        let maxVal = 0.0;
        for (let p = 0; p < NN; p++) {
          const r = Math.max(0.0, readBuf[p * 4]);
          const g = Math.max(0.0, readBuf[p * 4 + 1]);
          const b = Math.max(0.0, readBuf[p * 4 + 2]);
          rgb[p] = r;
          rgb[NN + p] = g;
          rgb[2 * NN + p] = b;
          if (r > maxVal) maxVal = r;
          if (g > maxVal) maxVal = g;
          if (b > maxVal) maxVal = b;
        }
        // If EDR/HDR values exceed 1.0, linearly compress headroom into [0..0.96] with ZERO white-halo clipping!
        if (maxVal > 1.01) {
          const invHdr = 0.96 / maxVal;
          for (let i = 0; i < 3 * NN; i++) rgb[i] = Math.min(1.0, rgb[i] * invHdr);
        }
        if (maxVal > 0.001) usedFloatGl = true;
      } catch (e) {
        usedFloatGl = false;
      }
    }

    if (!usedFloatGl) {
      const c = offCanvas || document.createElement("canvas");
      c.width = 256;
      c.height = 256;
      let ctx = null;
      try {
        ctx = c.getContext("2d", { willReadFrequently: true, colorSpace: "display-p3" });
      } catch (e) {}
      if (!ctx) ctx = c.getContext("2d", { willReadFrequently: true });
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, 256, 256);
      ctx.drawImage(sourceEl, sx, sy, cropSrcW, cropSrcH, 0, 0, 256, 256);

      const rgba = ctx.getImageData(0, 0, 256, 256).data;
      for (let p = 0; p < NN; p++) {
        rgb[p] = rgba[p * 4] / 255.0;
        rgb[NN + p] = rgba[p * 4 + 1] / 255.0;
        rgb[2 * NN + p] = rgba[p * 4 + 2] / 255.0;
      }
    }

    // Auto-Photometry Normalizer (`applyWhiteBalance === true` or `"auto"`):
    //   1. Dark-mode UI (median < 0.32): keep RAW untouched!
    //   2. Well-exposed bright screen (p95 >= 0.78, e.g. iPhone HDR MOV): keep RAW untouched so [0.85..1.0] white stroke halos are NEVER clipped!
    //   3. Underexposed gray screen (median >= 0.32 && p95 < 0.78, e.g. 0.58 gray WeChat video): stretch [p2..p96] -> [0..1]!
    if (applyWhiteBalance !== false) {
      const lumaHist = new Uint32Array(128);
      for (let i = 0; i < NN; i++) {
        const lum = 0.299 * rgb[i] + 0.587 * rgb[NN + i] + 0.114 * rgb[2 * NN + i];
        lumaHist[Math.min(127, Math.max(0, Math.floor(lum * 127.99)))]++;
      }
      let acc = 0, medianLum = 0.5, p95Lum = 0.95, blackFloor = 0.0;
      const tgtLow = Math.floor(NN * 0.02);
      const tgtMed = NN >> 1;
      const tgt95 = Math.floor(NN * 0.95);
      let gotLow = false, gotMed = false, got95 = false;
      for (let b = 0; b < 128; b++) {
        acc += lumaHist[b];
        if (!gotLow && acc >= tgtLow) { blackFloor = Math.min(0.32, b / 128.0); gotLow = true; }
        if (!gotMed && acc >= tgtMed) { medianLum = (b + 0.5) / 128.0; gotMed = true; }
        if (!got95 && acc >= tgt95)   { p95Lum = (b + 0.5) / 128.0; got95 = true; break; }
      }
      if (medianLum >= 0.32 && p95Lum < 0.78) {
        for (let ch = 0; ch < 3; ch++) {
          const base = ch * NN;
          const hist = new Uint32Array(128);
          for (let i = 0; i < NN; i++) {
            hist[Math.min(127, Math.max(0, Math.floor(rgb[base + i] * 127.99)))]++;
          }
          let accC = 0, whitePt = 0.96;
          const tgtHigh = Math.floor(NN * 0.95);
          for (let b = 0; b < 128; b++) {
            accC += hist[b];
            if (accC >= tgtHigh) {
              whitePt = Math.max(blackFloor + 0.28, (b + 0.5) / 128.0);
              break;
            }
          }
          const invSpan = 1.0 / Math.max(0.28, whitePt - blackFloor);
          for (let i = 0; i < NN; i++) {
            rgb[base + i] = Math.min(1.0, Math.max(0.0, (rgb[base + i] - blackFloor) * invSpan));
          }
        }
      }
    }
    return rgb;
  }

  function logitsToRawBits(logits) {
    const bits = new Uint8Array(32);
    for (let i = 0; i < 32; i++) bits[i] = logits[i] >= 0.0 ? 1 : 0;
    return bits;
  }

  function cosineLogits(la, lb) {
    let dot = 0.0, na = 0.0, nb = 0.0;
    for (let i = 0; i < 32; i++) {
      dot += la[i] * lb[i];
      na += la[i] * la[i];
      nb += lb[i] * lb[i];
    }
    return dot / (Math.sqrt(na * nb) + 1e-6);
  }

  function computeLockVerdict(zHistory, frameBitsHistory, cumLogits, weightHistory) {
    if (!frameBitsHistory || frameBitsHistory.length === 0) {
      return { isLocked: false, consistencyPct: 50.0, topQZ: 0.0 };
    }
    // Compare raw per-frame/per-region decoded bits against raw cumulative sign (unbiased by BCH snapping!)
    const predCum = new Uint8Array(32);
    for (let b = 0; b < 32; b++) predCum[b] = cumLogits[b] >= 0.0 ? 1 : 0;

    let rawAgreeSum = 0.0;
    let wAgreeSum = 0.0;
    let wTot = 0.0;
    for (let fi = 0; fi < frameBitsHistory.length; fi++) {
      const fb = frameBitsHistory[fi];
      let match = 0;
      for (let b = 0; b < 32; b++) if (fb[b] === predCum[b]) match++;
      const pct = (match / 32.0) * 100.0;
      rawAgreeSum += pct;
      const zVal = zHistory[fi] !== undefined ? zHistory[fi] : 2.2;
      const w = (weightHistory && weightHistory[fi] !== undefined)
        ? weightHistory[fi]
        : Math.max(0.04, Math.pow(Math.max(0.0, zVal - 1.85), 2.2));
      wAgreeSum += w * pct;
      wTot += w;
    }
    const rawConsistency = rawAgreeSum / frameBitsHistory.length;
    const weightedConsistency = wTot > 1e-8 ? (wAgreeSum / wTot) : rawConsistency;
    // Blend lock-weighted consistency (immune to 2-3 motion-blurred zoom frames) with raw consistency
    const consistencyPct = 0.68 * weightedConsistency + 0.32 * rawConsistency;

    const zSorted = zHistory.slice().sort((a, b) => a - b);
    const qIdx = Math.min(zSorted.length - 1, Math.floor(zSorted.length * 0.75));
    const topQZ = zSorted[qIdx] || 0.0;

    // Coding-theoretic BCH(32,21,d=6) syndrome check (random noise hits d=0 with p=0.048%, d<=1 with p=1.6%)
    const bch = softDecodeBCH32(cumLogits);
    const exactBchLock = bch !== null && (
      (bch.correctedBits === 0 && consistencyPct >= 57.0 && topQZ >= 2.35) ||
      (bch.correctedBits === 1 && consistencyPct >= 60.0 && topQZ >= 2.45)
    );

    let isLocked = false;
    if (frameBitsHistory.length < 3) {
      isLocked = topQZ >= 2.80 || exactBchLock;
    } else {
      isLocked = (consistencyPct >= 62.5 && topQZ >= 2.70) ||
                 (consistencyPct >= 65.0 && topQZ >= 2.45) ||
                 exactBchLock;
    }
    return { isLocked, consistencyPct, rawConsistency, weightedConsistency, topQZ, bchCorrected: bch ? bch.correctedBits : -1 };
  }

  const BCH_ALPH = " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-";
  const BCH_GEN = 0x769;
  let bchSyndTable = null;

  function bchSyndrome32(word32) {
    let rem = word32 >>> 1;
    for (let i = 30; i >= 10; i--) {
      if ((rem >>> i) & 1) rem ^= (BCH_GEN << (i - 10));
    }
    let pop = 0;
    for (let i = 0; i < 32; i++) pop ^= (word32 >>> i) & 1;
    return (((rem & 0x3ff) << 1) | pop) >>> 0; // 11-bit syndrome in [0..2047]
  }

  function getBchSyndromeTable() {
    if (bchSyndTable) return bchSyndTable;
    bchSyndTable = new Int32Array(2048);
    bchSyndTable.fill(-1);
    bchSyndTable[0] = 0;
    for (let i = 0; i < 32; i++) {
      const e1 = (1 << i) >>> 0;
      bchSyndTable[bchSyndrome32(e1)] = e1;
    }
    for (let i = 0; i < 32; i++) {
      for (let j = i + 1; j < 32; j++) {
        const e2 = ((1 << i) | (1 << j)) >>> 0;
        const syn = bchSyndrome32(e2);
        if (bchSyndTable[syn] === -1) bchSyndTable[syn] = e2;
      }
    }
    return bchSyndTable;
  }

  function softDecodeBCH32(logits) {
    const tbl = getBchSyndromeTable();
    let hardWord = 0;
    const order = [];
    for (let i = 0; i < 32; i++) {
      if (logits[i] >= 0.0) hardWord = (hardWord | (1 << (31 - i))) >>> 0;
      order.push({ idx: i, mag: Math.abs(logits[i]) });
    }
    order.sort((a, b) => a.mag - b.mag); // 6 least-confident bits first!

    let bestScore = -1e18;
    let bestCw = hardWord;
    let foundValid = false;

    for (let mask = 0; mask < 64; mask++) {
      let cand = hardWord;
      for (let k = 0; k < 6; k++) {
        if ((mask >>> k) & 1) {
          const bitPos = 31 - order[k].idx;
          cand = (cand ^ (1 << bitPos)) >>> 0;
        }
      }
      const syn = bchSyndrome32(cand);
      const err = tbl[syn];
      if (err === -1) continue;
      const cw = (cand ^ (err >>> 0)) >>> 0;
      const val21 = (cw >>> 11) & 0x1fffff;
      if (val21 >= 2085136) continue;

      // Evaluate exact soft log-likelihood correlation sum_i (2*c_i - 1) * logits[i]
      let sc = 0.0;
      let dist = 0;
      for (let i = 0; i < 32; i++) {
        const b = (cw >>> (31 - i)) & 1;
        sc += (b ? 1.0 : -1.0) * logits[i];
        if (b !== ((hardWord >>> (31 - i)) & 1)) dist++;
      }
      if (dist <= 6 && sc > bestScore) {
        bestScore = sc;
        bestCw = cw;
        foundValid = true;
      }
    }

    if (!foundValid) return null;
    let v = (bestCw >>> 11) & 0x1fffff;
    const chars = new Array(4);
    for (let i = 3; i >= 0; i--) {
      chars[i] = BCH_ALPH[v % 38];
      v = Math.floor(v / 38);
    }
    let errs = 0;
    for (let i = 0; i < 32; i++) {
      if (((bestCw >>> i) & 1) !== ((hardWord >>> i) & 1)) errs++;
    }
    return { cw32: bestCw >>> 0, text: chars.join("").trimEnd() || " ", correctedBits: errs };
  }

  function logitsToPayloadInfo(logits) {
    let rawBin = "";
    let confSum = 0.0;
    const rawBits = new Uint8Array(32);
    for (let i = 0; i < 32; i++) {
      const b = logits[i] >= 0.0 ? 1 : 0;
      rawBits[i] = b;
      rawBin += b ? "1" : "0";
      confSum += 1.0 / (1.0 + Math.exp(-Math.min(15.0, Math.abs(logits[i]))));
    }

    const bch = softDecodeBCH32(logits);
    if (bch) {
      let bin = "";
      const bits = new Uint8Array(32);
      for (let i = 0; i < 32; i++) {
        const b = (bch.cw32 >>> (31 - i)) & 1;
        bits[i] = b;
        bin += b ? "1" : "0";
      }
      const hex = "0x" + bch.cw32.toString(16).toUpperCase().padStart(8, "0");
      return {
        bits,
        bin,
        hex,
        ascii: bch.text,
        rawAscii: bch.text,
        correctedBits: bch.correctedBits,
        confidencePct: ((confSum / 32.0) * 100.0).toFixed(1),
      };
    }

    const val = parseInt(rawBin, 2) >>> 0;
    const hex = "0x" + val.toString(16).toUpperCase().padStart(8, "0");
    let ascii = "";
    let allPrintable = true;
    for (let c = 0; c < 4; c++) {
      const bv = parseInt(rawBin.slice(c * 8, (c + 1) * 8), 2);
      if (bv >= 32 && bv <= 126) ascii += String.fromCharCode(bv);
      else {
        allPrintable = false;
        ascii += "·";
      }
    }
    return {
      bits: rawBits,
      bin: rawBin,
      hex,
      ascii: allPrintable ? ascii : hex,
      rawAscii: ascii,
      correctedBits: 0,
      confidencePct: ((confSum / 32.0) * 100.0).toFixed(1),
    };
  }

  /**
   * Draws the Top-Left Forensic Watermark Decoding HUD onto a 2D Canvas context `ctx`.
   */
  function drawTopLeftHudCanvas(ctx, W, H, state) {
    const sc = Math.max(0.75, Math.min(1.5, Math.min(W, H) / 720.0));
    const pad = Math.round(14 * sc);
    const boxW = Math.min(W - 2 * pad, Math.round(545 * sc));
    const boxH = Math.min(H - 2 * pad, Math.round(216 * sc));
    const hdrH = Math.round(28 * sc);
    const isLocked = state.isLocked !== undefined ? state.isLocked : (state.zSync >= 2.55);

    ctx.save();
    ctx.fillStyle = "rgba(15, 23, 42, 0.86)";
    ctx.fillRect(pad, pad, boxW, boxH);
    ctx.strokeStyle = isLocked ? "#22c55e" : "#f59e0b";
    ctx.lineWidth = Math.max(1.5, 2 * sc);
    ctx.strokeRect(pad, pad, boxW, boxH);

    ctx.fillStyle = isLocked ? "rgba(11, 83, 148, 0.95)" : "rgba(146, 64, 14, 0.95)";
    ctx.fillRect(pad, pad, boxW, hdrH);

    ctx.fillStyle = "#ffffff";
    ctx.font = `bold ${Math.round(13 * sc)}px -apple-system, "PingFang SC", sans-serif`;
    const lockTxt = isLocked ? "BLIND SYNC LOCKED" : "NO EASS-MARK LOCK";
    ctx.fillText(
      `EASS-Mark Blind Decoder | ${lockTxt} (${state.timeStr || ""})`,
      pad + Math.round(10 * sc),
      pad + Math.round(19 * sc)
    );

    const y1 = pad + hdrH + Math.round(30 * sc);
    if (isLocked) {
      ctx.fillStyle = "#4ade80";
      ctx.font = `bold ${Math.round(20 * sc)}px ui-monospace, Menlo, "PingFang SC", monospace`;
      ctx.fillText(
        `Embedded Info: ${state.info.ascii}  (${state.info.hex})`,
        pad + Math.round(12 * sc),
        y1
      );
    } else {
      ctx.fillStyle = "#fbbf24";
      ctx.font = `bold ${Math.round(17.5 * sc)}px ui-monospace, Menlo, "PingFang SC", monospace`;
      ctx.fillText(
        `No EASS-Mark Detected (Noise: ${state.info.hex})`,
        pad + Math.round(12 * sc),
        y1
      );
    }

    const y2 = y1 + Math.round(23 * sc);
    ctx.fillStyle = "#e2e8f0";
    ctx.font = `600 ${Math.round(12.2 * sc)}px -apple-system, "PingFang SC", sans-serif`;
    const stabStr = state.consistencyPct !== undefined ? `Stability: ${state.consistencyPct.toFixed(1)}%` : `Conf: ${state.info.confidencePct}%`;
    ctx.fillText(
      `${stabStr} | Sync Peak Z=${state.zSync.toFixed(2)}σ | Scale: ${state.scaleName}`,
      pad + Math.round(12 * sc),
      y2
    );

    const y3 = y2 + Math.round(20 * sc);
    ctx.fillStyle = "#93c5fd";
    ctx.font = `${Math.round(11.5 * sc)}px ui-monospace, Menlo, monospace`;
    ctx.fillText(
      `Bits[0..31]: ${state.info.bin.slice(0, 16)} ${state.info.bin.slice(16)}`,
      pad + Math.round(12 * sc),
      y3
    );

    const bx0 = pad + Math.round(12 * sc);
    const by0 = y3 + Math.round(10 * sc);
    const bh = Math.round(17 * sc);
    const cellW = Math.max(4, Math.floor((290 * sc) / 32));
    for (let i = 0; i < 32; i++) {
      if (!isLocked) {
        ctx.fillStyle = state.info.bits[i] === 1 ? "#64748b" : "#475569";
      } else {
        ctx.fillStyle = state.info.bits[i] === 1 ? "#22c55e" : "#38bdf8";
      }
      ctx.fillRect(bx0 + i * cellW, by0, cellW - 1, bh);
    }

    ctx.fillStyle = "#cbd5e1";
    ctx.font = `${Math.round(11 * sc)}px -apple-system, "PingFang SC", sans-serif`;
    ctx.fillText(
      isLocked ? "Borderless <15% Micro-Lattice Blind Self-Synchronization" : "Unwatermarked / Non-EASS or Below YUV420 Floor",
      bx0,
      by0 + bh + Math.round(18 * sc)
    );

    // Mini diagnostic thumbnails (2D FFT & Blindly Rectified)
    const tSz = Math.round(68 * sc);
    const ty0 = pad + boxH - tSz - Math.round(12 * sc);
    const txRect = pad + boxW - tSz - Math.round(10 * sc);
    const txSpec = txRect - tSz - Math.round(8 * sc);
    if (state.specCanvas && state.rectCanvas && ty0 > y1 + 4) {
      ctx.drawImage(state.specCanvas, txSpec, ty0, tSz, tSz);
      ctx.drawImage(state.rectCanvas, txRect, ty0, tSz, tSz);
      ctx.strokeStyle = "#94a3b8";
      ctx.lineWidth = 1;
      ctx.strokeRect(txSpec, ty0, tSz, tSz);
      ctx.strokeRect(txRect, ty0, tSz, tSz);
      ctx.fillStyle = "#ffffff";
      ctx.font = `bold ${Math.round(9.5 * sc)}px sans-serif`;
      ctx.fillText("2D FFT", txSpec + 3, ty0 + tSz - 4);
      ctx.fillStyle = "#166534";
      ctx.fillText("Rectified", txRect + 3, ty0 + tSz - 4);
    }
    ctx.restore();
  }

  /**
   * Fast 3x faster scale probe: runs ONLY Whitener + 2D FFT + Mod-64 Circular Pilot Z-score
   * to identify the winning camera-to-screen zoom scale in ~350ms per candidate scale!
   */
  async function probeScaleLock256(rgb256, ortLib, modelDirPrefix) {
    const { ort, sW } = await initSessions(ortLib, modelDirPrefix);
    const NN = 256 * 256;
    const outW = await sW.run({ img_cap: new ort.Tensor("float32", rgb256, [1, 3, 256, 256]) });
    const carriers = outW.carriers.data;
    const px = estimatePeakFreq2D(carriers.subarray(0, NN));
    const py = estimatePeakFreq2D(carriers.subarray(NN, 2 * NN));
    const r1 = [16.0 * px.fu, 16.0 * px.fv];
    let r2 = [12.8 * py.fu, 12.8 * py.fv];
    if (r1[0] * r2[1] - r1[1] * r2[0] < 0.0) r2 = [-r2[0], -r2[1]];
    let Jcoarse = [r1, r2];
    if (Math.abs(Jcoarse[0][0] * Jcoarse[1][1] - Jcoarse[0][1] * Jcoarse[1][0]) < 0.04) {
      Jcoarse = [[1.0, 0.0], [0.0, 1.0]];
    }
    const coarseLock = circularPilotPhaseAndSign(carriers.subarray(2 * NN, 3 * NN), Jcoarse, [0.0, 0.0]);
    const snrPeak = 0.5 * (px.peakSnr + py.peakSnr);

    // Geometric well-conditioning of Jcoarse (penalize non-conjugate aspect mismatch & out-of-passband detJ)
    const n1 = Math.hypot(Jcoarse[0][0], Jcoarse[0][1]);
    const n2 = Math.hypot(Jcoarse[1][0], Jcoarse[1][1]);
    const aspect = Math.max(n1, n2) / (Math.min(n1, n2) + 1e-4);
    const detJ = Math.abs(Jcoarse[0][0] * Jcoarse[1][1] - Jcoarse[0][1] * Jcoarse[1][0]);
    let geomBonus = (aspect <= 1.42 ? 0.0 : -1.25 * (aspect - 1.42)) +
                    ((detJ >= 0.45 && detJ <= 2.10) ? 0.18 : -0.45);
    return {
      zSync: coarseLock.zSync + geomBonus,
      rawZSync: coarseLock.zSync,
      snrPeak,
      probeScore: coarseLock.zSync + geomBonus,
    };
  }

  global.EASSDecoderEngine = {
    ENGINE_VERSION,
    initSessions,
    uploadSourceToFloatSampler,
    probeScaleLock256,
    decodeCrop256,
    findBestTextCenters,
    grabScaledCenterCrop256,
    logitsToPayloadInfo,
    logitsToRawBits,
    cosineLogits,
    computeLockVerdict,
    drawTopLeftHudCanvas,
  };
})(typeof window !== "undefined" ? window : globalThis);
