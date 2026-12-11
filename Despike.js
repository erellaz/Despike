// ----------------------------------------------------------------------------
// Despike.js  -  PixInsight PJSR Script
// Attenuates the diffraction spikes of bright stars on a linear master.
//
// The spikes are predicted from the physics of the telescope (Fraunhofer diffraction of the spider vanes,
// averaged over the filter band and blurred by the spike kernel), fitted to the image by a robust
// inversion (star amplitudes and centres, vane widths, spike angles and their spread between the subs,
// kernel), refined by a small data-driven correction per spike arm held near zero by a prior, then
// subtracted, spikes and halos each in full or with a brightness-dependent fraction so that the noise left stays natural.
//
// DEVELOPMENT VERSION: the whole processing runs from a dialog (telescope, spider, filter, removal) on a mono master:
// star finding, inversion, joint fit, correction per arm, halos, rays, stubs, protected cores; despiked image, removed
// model and star table.  Verified in Node against the Python prototype and against mocks of PixInsight; first runs in
// PixInsight (0.8) on the NGC 1760 masters reproduce the Node results.  0.10: the halos held to a shared profile per
// master where they are faint (nebula kept), and the artefacts seen in 0.9 fixed (rings, spokes, dark streaks along the
// spikes near the cores, the hard edge of attenuate).  0.11: the removed area cleaned up (grain evened out, the lines
// along the spikes smoothed across them, dark patches filled).  0.12: on request, the saturated cores rebuilt last as
// synthetic stars (scientific: the flux measured from the spikes; aesthetic: the bright stars compressed).
//
// Version 0.12 (development)
// Author: Erellaz
// License: MIT (see the LICENSE file next to this script)
//
// Script > BlackRig > Despike
// ----------------------------------------------------------------------------

#feature-id    Despike : BlackRig > Despike
#feature-info  Attenuates the diffraction spikes of bright stars on a linear master by \
   physical modelling of the spider vanes and adaptive subtraction.

#include <pjsr/Sizer.jsh>
#include <pjsr/FrameStyle.jsh>
#include <pjsr/TextAlign.jsh>
#include <pjsr/StdButton.jsh>
#include <pjsr/StdIcon.jsh>
#include <pjsr/UndoFlag.jsh>
#include <pjsr/NumericControl.jsh>
#include <pjsr/SectionBar.jsh>
#include <pjsr/DataType.jsh>

#define DS_VERSION   "0.12"

// ============================================================================
// ==== CORE BEGIN
// Pure ES5, no PJSR objects.  Testable in Node.
//
// Coordinates: for a spike direction of angle theta, rho is the distance along the spike and t the
// distance across it (pixels).  A spike table holds the intensity I(rho, t) on a regular grid:
// rho = r0 + i*dr (i < nr), t = t0 + j*dt (j < nt), stored row-major in rho: data[i*nt + j].
// ============================================================================

function DS_sinc(x) {
   if (x === 0) return 1;
   var p = Math.PI * x;
   return Math.sin(p) / p;
}

// Members of one vane direction, in metres.  One member = one straight vane plate:
// w width, o offset of the plate across its length (double vanes: +-sep/2), L length, c centre along the length.
//   kind 'radial'   : one arm from the obstruction to the rim (Moana: 3 radial arms).
//   kind 'full'     : a vane across the aperture = two halves on opposite sides of the obstruction (CDK);
//                     widths [wA, wB] may differ (one arm carrying cables).
//   kind 'centred'  : one plate of length L through the centre (equivalent intensity to 'radial').
function DS_vaneMembers(D, eps, kind, widths, sep) {
   var r0 = eps * D / 2, r1 = D / 2, L = r1 - r0, cc = (r0 + r1) / 2, out = [], plates, i, k;
   plates = (sep > 0) ? [-sep / 2, sep / 2] : [0];
   if (kind === 'full') {
      var wA = widths[0], wB = widths.length > 1 ? widths[1] : widths[0];
      for (k = 0; k < plates.length; k++) out.push({ w: wA, o: plates[k], L: L, c: cc });
      for (k = 0; k < plates.length; k++) out.push({ w: wB, o: plates[k], L: L, c: -cc });
   } else {
      var c = (kind === 'radial') ? cc : 0;
      for (i = 0; i < plates.length; i++) out.push({ w: widths[0], o: plates[i], L: L, c: c });
   }
   return out;
}

// Band-averaged Fraunhofer intensity of one vane direction, flux-normalised to the open pupil area:
//   G(rho, t; lambda) = sum_m  w_m sinc(w_m xi) exp(-2 pi i o_m xi) * L_m sinc(L_m eta) exp(-2 pi i c_m eta)
//   xi = rho pix / (lambda F),  eta = t pix / (lambda F)
//   I = sum_lambda wt * |G|^2 (pix / (lambda F))^2 / A_pupil  /  sum wt
// opt: { members, F, pix, D, eps, lams[], wts[], rmax, tmax, dr, dt }
function DS_spikeTable(opt) {
   var dr = opt.dr || 1.0, dt = opt.dt || 0.5;
   var nr = Math.round(2 * opt.rmax / dr) + 1, nt = Math.round(2 * opt.tmax / dt) + 1;
   var r0 = -opt.rmax, t0 = -opt.tmax;
   var A = Math.PI * opt.D * opt.D / 4 * (1 - opt.eps * opt.eps);
   var M = opt.members.length, data = new Float64Array(nr * nt);
   var ar = new Float64Array(M * nr), ai = new Float64Array(M * nr), br = new Float64Array(M * nt), bi = new Float64Array(M * nt);
   var gr = new Float64Array(nt), gi = new Float64Array(nt);
   var wsum = 0, l, m, i, j, k;
   for (l = 0; l < opt.lams.length; l++) wsum += opt.wts[l];
   for (l = 0; l < opt.lams.length; l++) {
      var lam = opt.lams[l], s = opt.pix / (lam * opt.F), norm = opt.wts[l] * s * s / A / wsum;
      for (m = 0; m < M; m++) {
         var mb = opt.members[m];
         for (i = 0; i < nr; i++) {
            var xi = (r0 + i * dr) * s, amp = mb.w * DS_sinc(mb.w * xi), ph = -2 * Math.PI * mb.o * xi;
            ar[m * nr + i] = amp * Math.cos(ph); ai[m * nr + i] = amp * Math.sin(ph);
         }
         for (j = 0; j < nt; j++) {
            var eta = (t0 + j * dt) * s, bmp = mb.L * DS_sinc(mb.L * eta), ph2 = -2 * Math.PI * mb.c * eta;
            br[m * nt + j] = bmp * Math.cos(ph2); bi[m * nt + j] = bmp * Math.sin(ph2);
         }
      }
      for (i = 0; i < nr; i++) {
         for (j = 0; j < nt; j++) { gr[j] = 0; gi[j] = 0; }
         for (m = 0; m < M; m++) {
            var xr = ar[m * nr + i], xim = ai[m * nr + i], ob = m * nt;
            if (xr === 0 && xim === 0) continue;
            for (j = 0; j < nt; j++) {
               var yr = br[ob + j], yi = bi[ob + j];
               gr[j] += xr * yr - xim * yi; gi[j] += xr * yi + xim * yr;
            }
         }
         k = i * nt;
         for (j = 0; j < nt; j++) data[k + j] += norm * (gr[j] * gr[j] + gi[j] * gi[j]);
      }
   }
   return { nr: nr, nt: nt, r0: r0, t0: t0, dr: dr, dt: dt, data: data };
}

// Line-spread function of a 2-D Moffat (its integral along one axis): (1 + x^2/a^2)^-(beta - 1/2), unit sum,
// symmetric (centre sample at exactly 0).
function DS_moffatLSF(fwhm, beta, step, half) {
   var a = fwhm / (2 * Math.sqrt(Math.pow(2, 1 / beta) - 1)), n = Math.round(half / step);
   var k = new Float64Array(2 * n + 1), s = 0, i;
   for (i = -n; i <= n; i++) { var x = i * step; k[i + n] = Math.pow(1 + x * x / (a * a), -(beta - 0.5)); s += k[i + n]; }
   for (i = 0; i < k.length; i++) k[i] /= s;
   return k;
}

// Separable blur of a table with the spike kernel (zero outside the table): across (t) then along (rho).
function DS_blurTable(T, fwhm, beta, tmax) {
   var kt = DS_moffatLSF(fwhm, beta, T.dt, Math.min(tmax, 8 * fwhm)), kr = DS_moffatLSF(fwhm, beta, T.dr, 8 * fwhm);
   var nr = T.nr, nt = T.nt, tmp = new Float64Array(nr * nt), out = new Float64Array(nr * nt);
   var ht = (kt.length - 1) / 2, hr = (kr.length - 1) / 2, i, j, q, s;
   for (i = 0; i < nr; i++) {
      var o = i * nt;
      for (j = 0; j < nt; j++) {
         s = 0;
         var q0 = Math.max(-ht, -j), q1 = Math.min(ht, nt - 1 - j);
         for (q = q0; q <= q1; q++) s += kt[q + ht] * T.data[o + j + q];
         tmp[o + j] = s;
      }
   }
   for (i = 0; i < nr; i++) {
      var p0 = Math.max(-hr, -i), p1 = Math.min(hr, nr - 1 - i);
      for (j = 0; j < nt; j++) {
         s = 0;
         for (q = p0; q <= p1; q++) s += kr[q + hr] * tmp[(i + q) * nt + j];
         out[i * nt + j] = s;
      }
   }
   return { nr: nr, nt: nt, r0: T.r0, t0: T.t0, dr: T.dr, dt: T.dt, data: out };
}

// Angle mixture of the subs that made the master: a sub's spike rotated by a small angle d sits at
// t = rho tan(d) in the reference coordinates, so  T_mix(rho, t) = sum_i w_i T(rho, t - rho tan d_i) / sum w_i.
// deltas in degrees.  Linear interpolation across t; zero for positions outside [first, last] sample (the
// table border carries no physics; this matches the prototype's interpolation exactly).
function DS_mixTable(T, deltas, weights) {
   var nr = T.nr, nt = T.nt, out = new Float64Array(nr * nt), wsum = 0, n, i, j;
   for (n = 0; n < deltas.length; n++) wsum += weights[n];
   for (n = 0; n < deltas.length; n++) {
      var w = weights[n] / wsum, tn = Math.tan(deltas[n] * Math.PI / 180);
      for (i = 0; i < nr; i++) {
         var rho = T.r0 + i * T.dr, sh = rho * tn / T.dt, o = i * nt;
         for (j = 0; j < nt; j++) {
            var x = j - sh;
            if (x < 0 || x > nt - 1) continue;
            var x0 = Math.floor(x), f = x - x0, v1 = (x0 + 1 < nt) ? T.data[o + x0 + 1] : 0;
            out[o + j] += w * ((1 - f) * T.data[o + x0] + f * v1);
         }
      }
   }
   return { nr: nr, nt: nt, r0: T.r0, t0: T.t0, dr: T.dr, dt: T.dt, data: out };
}

// Gauss-Hermite nodes (probabilists') for a Gaussian angle cluster of centre mu and spread s (degrees): 9 points.
var DS_GH9 = { x: [-4.512745863399783, -3.205429002856470, -2.076847978677830, -1.023255663789133, 0,
                    1.023255663789133, 2.076847978677830, 3.205429002856470, 4.512745863399783],
               w: [2.234584400774660e-5, 2.789141321231770e-3, 4.991640676521786e-2, 2.440975028949394e-1, 4.063492063492063e-1,
                   2.440975028949394e-1, 4.991640676521786e-2, 2.789141321231770e-3, 2.234584400774660e-5] };
function DS_clusterTable(T, mu, s) {
   if (s < 2e-3) return DS_mixTable(T, [mu], [1]);
   var d = [], k;
   for (k = 0; k < 9; k++) d.push(mu + s * DS_GH9.x[k]);
   return DS_mixTable(T, d, DS_GH9.w);
}

// Bilinear lookup; zero outside [first, last] sample in either direction.
function DS_lookup(T, rho, t) {
   var x = (rho - T.r0) / T.dr, y = (t - T.t0) / T.dt, nr = T.nr, nt = T.nt, d = T.data;
   if (x < 0 || y < 0 || x > nr - 1 || y > nt - 1) return 0;
   var x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0, x1 = Math.min(x0 + 1, nr - 1), y1 = Math.min(y0 + 1, nt - 1);
   return (1 - fx) * ((1 - fy) * d[x0 * nt + y0] + fy * d[x0 * nt + y1]) + fx * ((1 - fy) * d[x1 * nt + y0] + fy * d[x1 * nt + y1]);
}

// Fraction of the modelled spike or halo S to remove at a pixel, sky level B, allowed noise excess e (0.10 = 10 %).
// The noise rule leaves S' >= (B + S) / (1 + e)^2 - B, so that sqrt(1 + S/B) <= (1 + e) sqrt(1 + S'/B): nothing left
// below S0 = B ((1 + e)^2 - 1), a growing part above.  That kink reads as a dark ring around an attenuated halo, and as
// dark flanks along an attenuated spike, under a screen stretch (0.9 in PixInsight).  Below S1 = 3 S0 the part left is
// the smooth S' = c S^1.5 instead, joined to the rule with the same slope at S1; it is above what the rule asks, so it
// never adds noise (p = 1.5 rather than 2 or 3: the softest edge on the NGC 1760 masters).  Times the user's strength.
function DS_attenuation(S, B, e, strength) {
   if (!(S > 0)) return 0;
   var k = 1 / ((1 + e) * (1 + e)), S1 = 3 * B * ((1 + e) * (1 + e) - 1), left;
   if (S < S1) left = k / (1.5 * Math.sqrt(S1)) * S * Math.sqrt(S);
   else left = (B + S) * k - B;
   return (1 - DS_clip(left / S, 0, 1)) * strength;
}

// ---------------------------------------------------------------------------
// Small numerical helpers
// ---------------------------------------------------------------------------

// k-th smallest of a[0..n) (a is modified: partially reordered).  Hoare quickselect.
function DS_select(a, n, k) {
   var lo = 0, hi = n - 1;
   while (hi > lo) {
      var pivot = a[(lo + hi) >> 1], i = lo, j = hi;
      while (i <= j) {
         while (a[i] < pivot) i++;
         while (a[j] > pivot) j--;
         if (i <= j) { var t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
      }
      if (k <= j) hi = j; else if (k >= i) lo = i; else return a[k];
   }
   return a[k];
}
// Median of src[start .. start+n) as numpy (mean of the two middle values for even n); scratch is a Float64Array >= n.
function DS_median(src, start, n, scratch) {
   if (n <= 0) return NaN;
   var i;
   for (i = 0; i < n; i++) scratch[i] = src[start + i];
   var m = n >> 1, hi = DS_select(scratch, n, m);
   if (n & 1) return hi;
   var lo = -Infinity;
   for (i = 0; i < m; i++) if (scratch[i] > lo) lo = scratch[i];
   return 0.5 * (lo + hi);
}
// Cholesky factorisation in place of a symmetric positive-definite matrix A (n x n, row-major, lower triangle used).
function DS_cholesky(A, n) {
   var i, j, k, s;
   for (j = 0; j < n; j++) {
      s = A[j * n + j];
      for (k = 0; k < j; k++) s -= A[j * n + k] * A[j * n + k];
      if (!(s > 0)) throw new Error("DS_cholesky: matrix not positive definite at " + j);
      var d = Math.sqrt(s); A[j * n + j] = d;
      for (i = j + 1; i < n; i++) {
         s = A[i * n + j];
         for (k = 0; k < j; k++) s -= A[i * n + k] * A[j * n + k];
         A[i * n + j] = s / d;
      }
   }
   return A;
}
// Solve L L^T x = b with the factor from DS_cholesky; returns a new Float64Array.
function DS_cholSolve(L, n, b) {
   var x = new Float64Array(n), i, k, s;
   for (i = 0; i < n; i++) { s = b[i]; for (k = 0; k < i; k++) s -= L[i * n + k] * x[k]; x[i] = s / L[i * n + i]; }
   for (i = n - 1; i >= 0; i--) { s = x[i]; for (k = i + 1; k < n; k++) s -= L[k * n + i] * x[k]; x[i] = s / L[i * n + i]; }
   return x;
}
function DS_solveSPD(A, n, b) { return DS_cholSolve(DS_cholesky(new Float64Array(A), n), n, b); }
// Accumulate the normal matrix of sparse prior rows (each {idx: [], val: []}) into A (n x n).
function DS_addRowsNormal(A, n, rows) {
   for (var r = 0; r < rows.length; r++) {
      var ix = rows[r].idx, v = rows[r].val, a, b;
      for (a = 0; a < ix.length; a++) for (b = 0; b < ix.length; b++) A[ix[a] * n + ix[b]] += v[a] * v[b];
   }
}
function DS_clip(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }
function DS_copy(a) { var o = [], i; for (i = 0; i < a.length; i++) o.push(a[i]); return o; }
// Robust median of non-empty cells: cell ids (integers 0..ncell-1) of the selected samples, their values and levels.
// Returns {ids, cnt, med, lev} for the non-empty cells in increasing id order (numpy np.unique order).
function DS_cellMedians(cell, v, lev, nsel, ncell) {
   var counts = new Int32Array(ncell + 1), i, c;
   for (i = 0; i < nsel; i++) counts[cell[i] + 1]++;
   for (c = 0; c < ncell; c++) counts[c + 1] += counts[c];
   var pos = new Int32Array(counts), vs = new Float64Array(nsel), ls = new Float64Array(nsel);
   for (i = 0; i < nsel; i++) { var p = pos[cell[i]]++; vs[p] = v[i]; ls[p] = lev[i]; }
   var ids = [], cnt = [], med = [], lv = [], scratch = new Float64Array(Math.max(1, nsel));
   for (c = 0; c < ncell; c++) {
      var n = counts[c + 1] - counts[c];
      if (n > 0) { ids.push(c); cnt.push(n); med.push(DS_median(vs, counts[c], n, scratch)); lv.push(DS_median(ls, counts[c], n, scratch)); }
   }
   return { ids: ids, cnt: cnt, med: med, lev: lv };
}
function DS_arrMedian(arr) { var s = new Float64Array(arr.length); return DS_median(arr, 0, arr.length, s); }

// ---------------------------------------------------------------------------
// Halo basis (prototype jointhalo.py).  Per star: hat functions in log r around a fixed centre (node ratio Q) times
// 1, cos(m phi), sin(m phi) for m = 1..mmax, plus a sky plane (1, dx/1000, dy/1000).  The m = 0 part is pinned to zero
// at the outermost node.  A halo object: {cx, cy, Q, MMAX, nodes[], beta[], slopes[] (optional, see DS_haloRow)}.
// ---------------------------------------------------------------------------
function DS_haloNodes(rin, rmax, Q) {
   var n = Math.ceil(Math.log(rmax / rin) / Math.log(Q)) + 1, out = [], i;
   for (i = 0; i < n; i++) out.push(rin * Math.pow(Q, i));
   return out;
}
function DS_haloNcols(n, mmax) { return (n - 1) + 2 * mmax * n + 3; }
// Sparse design row of one pixel: fills idx[], val[] and returns the number of entries.  sl (optional): the power-law
// slope of each node interval; between nodes j and j+1 the value is then (1 - f) b_j (r/r_j)^-s + f b_j+1 (r/r_j+1)^-s,
// which follows a power law exactly where linear interpolation in log r does not: on a halo falling as r^-5 near the
// core, nodes 12 % apart, the linear one overshoots by 4 % between nodes and the fit answers with rings of several sigma
// (0.9, brightest star of the NGC 1760 masters).
function DS_haloRow(nodes, Q, mmax, cx, cy, x, y, idx, val, sl) {
   var n = nodes.length, dx = x - cx, dy = y - cy, r = Math.sqrt(dx * dx + dy * dy), ph = Math.atan2(dy, dx);
   var u = DS_clip(Math.log(Math.max(r, 1e-3) / nodes[0]) / Math.log(Q), 0, n - 1 - 1e-9), j = Math.floor(u), f = u - j, k = 0, m;
   var g0 = 1 - f, g1 = f;
   if (sl && sl[j]) { var rr = DS_clip(r, nodes[0], nodes[n - 1]); g0 *= Math.pow(rr / nodes[j], -sl[j]); g1 *= Math.pow(rr / nodes[Math.min(j + 1, n - 1)], -sl[j]); }
   if (j < n - 1) { idx[k] = j; val[k++] = g0; }
   if (j + 1 < n - 1) { idx[k] = j + 1; val[k++] = g1; }
   var off = n - 1;
   for (m = 1; m <= mmax; m++) {
      var c = Math.cos(m * ph), s = Math.sin(m * ph);
      idx[k] = off + j; val[k++] = g0 * c;
      if (j + 1 < n) { idx[k] = off + j + 1; val[k++] = g1 * c; }
      off += n;
      idx[k] = off + j; val[k++] = g0 * s;
      if (j + 1 < n) { idx[k] = off + j + 1; val[k++] = g1 * s; }
      off += n;
   }
   idx[k] = off; val[k++] = 1; idx[k] = off + 1; val[k++] = dx / 1000; idx[k] = off + 2; val[k++] = dy / 1000;
   return k;
}
function DS_haloEval(h, x, y) {
   var idx = new Int32Array(64), val = new Float64Array(64), k = DS_haloRow(h.nodes, h.Q, h.MMAX, h.cx, h.cy, x, y, idx, val, h.slopes), s = 0;
   for (var i = 0; i < k; i++) s += h.beta[idx[i]] * val[i];
   return s;
}
function DS_haloSky(h, x, y) { var b = h.beta, L = b.length; return b[L - 3] + b[L - 2] * (x - h.cx) / 1000 + b[L - 1] * (y - h.cy) / 1000; }
// m = 0 profile at the nodes and the amplitude of each harmonic m (array of arrays).
function DS_haloParts(h) {
   var n = h.nodes.length, b = h.beta, m0 = [], amp = [], j, m;
   for (j = 0; j < n - 1; j++) m0.push(b[j]);
   m0.push(0);
   var off = n - 1;
   for (m = 1; m <= h.MMAX; m++) {
      var a = [];
      for (j = 0; j < n; j++) a.push(Math.sqrt(b[off + j] * b[off + j] + b[off + n + j] * b[off + n + j]));
      amp.push(a); off += 2 * n;
   }
   return { nodes: h.nodes, m0: m0, amp: amp };
}
function DS_haloInwardSlope(h) {
   var p = DS_haloParts(h);
   if (p.m0[0] > 0 && p.m0[1] > 0) return DS_clip(-Math.log(p.m0[1] / p.m0[0]) / Math.log(p.nodes[1] / p.nodes[0]), 1, 6);
   return 3.0;
}
// Halo + sky; inside the first node the halo above the sky continues as the power law (r0/r)^n down to rc, nothing inside rc.
function DS_haloEvalExt(h, x, y, rc) {
   var v = DS_haloEval(h, x, y), nd0 = h.nodes[0];
   if (rc === undefined || rc === null || rc >= nd0) return v;
   var dx = x - h.cx, dy = y - h.cy, r = Math.sqrt(dx * dx + dy * dy);
   if (r >= nd0) return v;
   var sky = DS_haloSky(h, x, y);
   if (r < rc) return sky;
   return sky + (v - sky) * Math.pow(nd0 / Math.max(r, 1e-3), DS_haloInwardSlope(h));
}
// Prior rows (each already divided by its sd): smooth in log r (2nd differences, sd curv*(level+sigma)); m >= 1 terms
// also shrunk to zero (sd ridge*(level+sigma)); level = |h0| at each node.  ridge = Infinity gives smoothness only.
function DS_haloPriorRows(nodes, mmax, h0, sig, curv, ridge) {
   var n = nodes.length, rows = [], j, m, part, lev = [];
   for (j = 0; j < n; j++) lev.push(Math.abs(h0[j]) + sig);
   for (j = 1; j < n - 1; j++) {
      var s = curv * lev[j], ix = [], vv = [];
      if (j - 1 < n - 1) { ix.push(j - 1); vv.push(1 / s); }
      if (j < n - 1) { ix.push(j); vv.push(-2 / s); }
      if (j + 1 < n - 1) { ix.push(j + 1); vv.push(1 / s); }
      rows.push({ idx: ix, val: vv });
   }
   var off = n - 1;
   for (m = 1; m <= mmax; m++) for (part = 0; part < 2; part++) {
      if (isFinite(ridge)) for (j = 0; j < n; j++) rows.push({ idx: [off + j], val: [1 / (ridge * lev[j])] });
      for (j = 1; j < n - 1; j++) { var s2 = curv * lev[j]; rows.push({ idx: [off + j - 1, off + j, off + j + 1], val: [1 / s2, -2 / s2, 1 / s2] }); }
      off += n;
   }
   return rows;
}
// Robust linear halo solve (prototype halo_refit.py / halo_shared.py): pixels xs, ys with values d (data minus spikes) and
// noise sd sdp; prior rows (a row with a target t, already divided by its sd, pulls toward t instead of 0); optional
// diagonal prior with mean b0 and sd psd (Infinity = none) on the first nc-3 columns.
// IRLS with Cauchy weights (scale 3), 'iters' iterations.  Returns the coefficient vector.
function DS_haloSolve(nodes, Q, mmax, cx, cy, xs, ys, d, sdp, rows, b0, psd, iters) {
   var nc = DS_haloNcols(nodes.length, mmax), N = d.length, idx = new Int32Array(64), val = new Float64Array(64), i, a, b, k, it;
   var rowsIdx = new Int32Array(N * 24), rowsVal = new Float64Array(N * 24), rowsN = new Uint8Array(N);
   for (i = 0; i < N; i++) {
      k = DS_haloRow(nodes, Q, mmax, cx, cy, xs[i], ys[i], idx, val); rowsN[i] = k;
      for (a = 0; a < k; a++) { rowsIdx[i * 24 + a] = idx[a]; rowsVal[i * 24 + a] = val[a]; }
   }
   var P = new Float64Array(nc * nc), pr = new Float64Array(nc);
   DS_addRowsNormal(P, nc, rows);
   for (a = 0; a < rows.length; a++) if (rows[a].t !== undefined) for (b = 0; b < rows[a].idx.length; b++) pr[rows[a].idx[b]] += rows[a].val[b] * rows[a].t;
   if (psd) for (a = 0; a < nc - 3; a++) if (isFinite(psd[a])) { var w0 = 1 / (psd[a] * psd[a]); P[a * nc + a] += w0; pr[a] += w0 * b0[a]; }
   var wgt = new Float64Array(N), beta = null;
   for (i = 0; i < N; i++) wgt[i] = 1;
   for (it = 0; it < iters; it++) {
      var A = new Float64Array(P), rhs = new Float64Array(pr);
      for (i = 0; i < N; i++) {
         var w = wgt[i] / (sdp[i] * sdp[i]), o = i * 24, kk = rowsN[i];
         for (a = 0; a < kk; a++) {
            var ia = rowsIdx[o + a], va = rowsVal[o + a] * w;
            rhs[ia] += va * d[i];
            for (b = 0; b < kk; b++) A[ia * nc + rowsIdx[o + b]] += va * rowsVal[o + b];
         }
      }
      beta = DS_solveSPD(A, nc, rhs);
      for (i = 0; i < N; i++) {
         var s = 0, o2 = i * 24;
         for (a = 0; a < rowsN[i]; a++) s += beta[rowsIdx[o2 + a]] * rowsVal[o2 + a];
         var z = (d[i] - s) / sdp[i] / 3; wgt[i] = 1 / (1 + z * z);
      }
   }
   return beta;
}

// ---------------------------------------------------------------------------
// Rays (prototype rays.py): fine angular structure around a bright star.  Field c[phi bin][log-r node], hat functions
// in log r (ratio 1.25); data = robust medians of the residual in cells (r ratio 1.06 but >= 1 px, angle bins); spike
// corridors and field stars excluded by the caller's 'use' mask; prior size per node from the data (empirical Bayes:
// ring offset and spread of the cell medians minus their noise); unsupported angle bins interpolated circularly.
// Inputs on a patch: arrays of length w*h (row-major), patch origin x0, y0.
// ---------------------------------------------------------------------------
var DS_RAYS = { QR: 1.25, RC: 1.06 };
function DS_rayEdges(rin, last, RC) { var e = [rin]; while (e[e.length - 1] < last) e.push(Math.max(e[e.length - 1] * RC, e[e.length - 1] + 1)); return e; }
function DS_searchLeft(arr, v) { var lo = 0, hi = arr.length; while (lo < hi) { var mid = (lo + hi) >> 1; if (arr[mid] < v) lo = mid + 1; else hi = mid; } return lo; }
function DS_raysFit(E, use, halo, w, h, x0, y0, cx, cy, rin, rmax, sig, B, nphi) {
   var QR = DS_RAYS.QR, NPHI = nphi || Math.round(DS_clip(Math.round(Math.PI * rin), 72, 360)), i, q, b;
   var nN = Math.ceil(Math.log(rmax / rin) / Math.log(QR)) + 1, nodes = [];
   for (q = 0; q < nN; q++) nodes.push(rin * Math.pow(QR, q));
   var redges = DS_rayEdges(rin, nodes[nN - 1], DS_RAYS.RC), nR = redges.length - 1, last = redges[nR];
   var N = w * h, cell = new Int32Array(N), vv = new Float64Array(N), lv = new Float64Array(N), ns = 0;
   for (i = 0; i < N; i++) {
      if (!use[i]) continue;
      var dx = (x0 + (i % w)) - cx, dy = (y0 + Math.floor(i / w)) - cy, r = Math.sqrt(dx * dx + dy * dy);
      if (r < rin || r >= last) continue;
      var ph = Math.atan2(dy, dx) * 180 / Math.PI; ph = ((ph % 360) + 360) % 360;
      var ir = DS_searchLeft(redges, r) - 1, ip = Math.floor(ph * NPHI / 360) % NPHI;
      if (ir < 0) continue;
      cell[ns] = ip * nR + ir; vv[ns] = E[i]; lv[ns] = Math.max(halo[i], 0); ns++;
   }
   var cm = DS_cellMedians(cell, vv, lv, ns, NPHI * nR), nc = cm.ids.length;
   var rmid = new Float64Array(nc), pb = new Int32Array(nc), jj = new Int32Array(nc), ff = new Float64Array(nc), varc = new Float64Array(nc);
   for (i = 0; i < nc; i++) {
      var ri = cm.ids[i] % nR; rmid[i] = Math.sqrt(redges[ri] * redges[ri + 1]); pb[i] = Math.floor(cm.ids[i] / nR);
      var u = DS_clip(Math.log(rmid[i] / nodes[0]) / Math.log(QR), 0, nN - 1 - 1e-9); jj[i] = Math.floor(u); ff[i] = u - jj[i];
      varc[i] = sig * sig * 1.5708 / (cm.cnt[i] + 0.5708) * (1 + cm.lev[i] / B);
   }
   // empirical-Bayes prior size per node
   var sc = new Float64Array(nN);
   for (q = 0; q < nN; q++) {
      var near = [], lq = Math.log(QR);
      for (i = 0; i < nc; i++) if (Math.abs(Math.log(rmid[i] / nodes[q])) < lq / 2) near.push(i);
      if (near.length < 20) { near = []; for (i = 0; i < nc; i++) if (Math.abs(Math.log(rmid[i] / nodes[q])) < lq * 1.5) near.push(i); }
      if (near.length < 8) { sc[q] = 0.05 * sig; continue; }
      var mv = [], vr = [];
      for (i = 0; i < near.length; i++) { mv.push(cm.med[near[i]]); vr.push(varc[near[i]]); }
      var md = DS_arrMedian(mv), dev = [];
      for (i = 0; i < mv.length; i++) dev.push(Math.abs(mv[i] - md));
      var spr = 1.4826 * DS_arrMedian(dev), sobs2 = md * md + spr * spr;
      sc[q] = Math.sqrt(Math.max(0, sobs2 - DS_arrMedian(vr))) + 0.05 * sig;
   }
   var PtP = new Float64Array(nN * nN), rows = [];
   for (q = 0; q < nN; q++) rows.push({ idx: [q], val: [1 / sc[q]] });
   for (q = 0; q < nN - 2; q++) { var sd = 0.5 * sc[q + 1]; rows.push({ idx: [q, q + 1, q + 2], val: [1 / sd, -2 / sd, 1 / sd] }); }
   DS_addRowsNormal(PtP, nN, rows);
   // per angle bin: (X^T W X + P^T P) c = X^T W m
   var C = [], good = [], byBin = [];
   for (b = 0; b < NPHI; b++) byBin.push([]);
   for (i = 0; i < nc; i++) byBin[pb[i]].push(i);
   for (b = 0; b < NPHI; b++) {
      var A = new Float64Array(PtP), rhs = new Float64Array(nN), Ad = new Float64Array(nN), L = byBin[b];
      if (L.length === 0) { C.push(new Float64Array(nN)); good.push(new Uint8Array(nN)); continue; }
      for (var t = 0; t < L.length; t++) {
         var c = L[t], j0 = jj[c], j1 = Math.min(j0 + 1, nN - 1), wv = 1 / varc[c], a0 = 1 - ff[c], a1 = ff[c];
         A[j0 * nN + j0] += wv * a0 * a0; Ad[j0] += wv * a0 * a0; rhs[j0] += wv * a0 * cm.med[c];
         A[j0 * nN + j1] += wv * a0 * a1; A[j1 * nN + j0] += wv * a0 * a1;
         A[j1 * nN + j1] += wv * a1 * a1; Ad[j1] += wv * a1 * a1; rhs[j1] += wv * a1 * cm.med[c];
      }
      C.push(DS_solveSPD(A, nN, rhs));
      var g = new Uint8Array(nN);
      for (q = 0; q < nN; q++) g[q] = (Ad[q] * sc[q] * sc[q] >= 1.0) ? 1 : 0;
      good.push(g);
   }
   // interpolate unsupported angle bins circularly (numpy interp with period)
   for (q = 0; q < nN; q++) {
      var gi = [];
      for (b = 0; b < NPHI; b++) if (good[b][q]) gi.push(b);
      if (gi.length < 3) { for (b = 0; b < NPHI; b++) C[b][q] = 0; continue; }
      for (b = 0; b < NPHI; b++) {
         if (good[b][q]) continue;
         var k2 = DS_searchLeft(gi, b), lo = (k2 - 1 + gi.length) % gi.length, hi = k2 % gi.length;
         var blo = gi[lo] - (gi[lo] > b ? NPHI : 0), bhi = gi[hi] + (gi[hi] < b ? NPHI : 0);
         C[b][q] = C[gi[lo]][q] + (C[gi[hi]][q] - C[gi[lo]][q]) * (b - blo) / (bhi - blo);
      }
   }
   var Cout = [];
   for (b = 0; b < NPHI; b++) Cout.push(Array.prototype.slice.call(C[b]));
   var sco = [];
   for (q = 0; q < nN; q++) sco.push(sc[q] / sig);
   return { nphi: NPHI, cx: cx, cy: cy, nodes: nodes, C: Cout, prior_sd_sigma: sco, ncells: nc };
}
// inner = [rc, n] or null: continue inward from the first node to rc as (r0/r)^n.
function DS_raysEval(R, x, y, inner) {
   var nodes = R.nodes, nN = nodes.length, NPHI = R.nphi, C = R.C, QR = DS_RAYS.QR;
   var dx = x - R.cx, dy = y - R.cy, r = Math.sqrt(dx * dx + dy * dy), scale = 1;
   if (inner && r >= inner[0] && r < nodes[0]) { scale = Math.pow(nodes[0] / r, inner[1]); r = nodes[0]; }
   if (r < nodes[0]) return 0;
   var ph = Math.atan2(dy, dx) * 180 / Math.PI; ph = ((ph % 360) + 360) % 360;
   var u = Math.log(Math.max(r, 1e-3) / nodes[0]) / Math.log(QR), fade = DS_clip(1 - (u - (nN - 1)), 0, 1);
   if (fade <= 0) return 0;
   var uu = DS_clip(u, 0, nN - 1 - 1e-9), j = Math.floor(uu), f = uu - j, j1 = Math.min(j + 1, nN - 1);
   var pf = ph * NPHI / 360 - 0.5, p0 = Math.floor(pf), g = pf - p0;
   p0 = ((p0 % NPHI) + NPHI) % NPHI; var p1 = (p0 + 1) % NPHI;
   var v0 = (1 - f) * C[p0][j] + f * C[p0][j1], v1 = (1 - f) * C[p1][j] + f * C[p1][j1];
   return ((1 - g) * v0 + g * v1) * fade * scale;
}

// ---------------------------------------------------------------------------
// Spike stubs (prototype stubs.py): the spike residual near the core inside one arm's corridor.  Arm coordinates
// rho (along), t (across).  Field c[t bin (1 px, |t| <= TW)][log-rho node (ratio 1.08)], cells rho ratio 1.03 but >= 1 px;
// prior size per node from the corridor centre (|t| <= 1.5 fwhm) and from the spike's own level; joint solve over t
// with smoothness along rho and across the spike (no sharper than the blur).  Noise of a cell median of n pixels:
// sigma^2 pi/2 / (n + pi/2 - 1) (exact for n = 1, pi/2 sigma^2 / n for large n), so that 1-pixel cells are not taken
// as 1.57 times noisier than they are.
// ---------------------------------------------------------------------------
var DS_STUBS = { QR: 1.08, RC: 1.03, TW: 13 };
function DS_stubsFit(E, use, level, w, h, x0, y0, cx, cy, ang, rin, rmax, sig, B, fwhm) {
   var QR = DS_STUBS.QR, TW = DS_STUBS.TW, nT = 2 * TW + 1, i, q, b;
   var nN = Math.ceil(Math.log(rmax / rin) / Math.log(QR)) + 1, nodes = [];
   for (q = 0; q < nN; q++) nodes.push(rin * Math.pow(QR, q));
   var redges = DS_rayEdges(rin, nodes[nN - 1], DS_STUBS.RC), nR = redges.length - 1, last = redges[nR];
   var u0 = ang * Math.PI / 180, cu = Math.cos(u0), su = Math.sin(u0);
   var N = w * h, cell = new Int32Array(N), vv = new Float64Array(N), lv = new Float64Array(N), ns = 0;
   for (i = 0; i < N; i++) {
      if (!use[i]) continue;
      var dx = (x0 + (i % w)) - cx, dy = (y0 + Math.floor(i / w)) - cy, rho = dx * cu + dy * su, t = -dx * su + dy * cu;
      if (rho < rin || rho >= last || Math.abs(t) > TW + 0.5) continue;
      var ir = DS_searchLeft(redges, rho) - 1, it = DS_clip(Math.round(t) + TW, 0, nT - 1);
      if (ir < 0) continue;
      cell[ns] = it * nR + ir; vv[ns] = E[i]; lv[ns] = Math.max(level[i], 0); ns++;
   }
   var cm = DS_cellMedians(cell, vv, lv, ns, nT * nR), nc = cm.ids.length;
   var rmid = new Float64Array(nc), tb = new Int32Array(nc), jj = new Int32Array(nc), ff = new Float64Array(nc), varc = new Float64Array(nc);
   for (i = 0; i < nc; i++) {
      var ri = cm.ids[i] % nR; rmid[i] = Math.sqrt(redges[ri] * redges[ri + 1]); tb[i] = Math.floor(cm.ids[i] / nR);
      var u = DS_clip(Math.log(rmid[i] / nodes[0]) / Math.log(QR), 0, nN - 1 - 1e-9); jj[i] = Math.floor(u); ff[i] = u - jj[i];
      varc[i] = sig * sig * 1.5708 / (cm.cnt[i] + 0.5708) * (1 + cm.lev[i] / B);
   }
   var tcen = Math.max(2, 1.5 * fwhm), sc = new Float64Array(nN), lq = Math.log(QR);
   for (q = 0; q < nN; q++) {
      var near = [], wide = Math.max(lq * 1.5, Math.log(1 + 2.0 / nodes[q]));
      for (i = 0; i < nc; i++) if (Math.abs(tb[i] - TW) <= tcen && Math.abs(Math.log(rmid[i] / nodes[q])) < lq / 2) near.push(i);
      if (near.length < 10) { near = []; for (i = 0; i < nc; i++) if (Math.abs(tb[i] - TW) <= tcen && Math.abs(Math.log(rmid[i] / nodes[q])) < wide) near.push(i); }
      if (near.length < 6) { sc[q] = 0.05 * sig; continue; }
      var s2 = 0, vr = [];
      for (i = 0; i < near.length; i++) { s2 += cm.med[near[i]] * cm.med[near[i]]; vr.push(varc[near[i]]); }
      // plus half the spike above its flanks: near the core the observed spike dips and peaks by 1-3 sigma along the arm
      // (0.9: the prior from the data alone fell to 0.05 sigma there and left dark streaks along the arms)
      var lc = [], lf = [];
      for (i = 0; i < nc; i++) if (Math.abs(Math.log(rmid[i] / nodes[q])) < wide) { if (Math.abs(tb[i] - TW) <= 1) lc.push(cm.lev[i]); else if (Math.abs(tb[i] - TW) >= TW - 3) lf.push(cm.lev[i]); }
      var spk = (lc.length && lf.length) ? Math.max(0, DS_arrMedian(lc) - DS_arrMedian(lf)) : 0, eb = Math.sqrt(Math.max(0, s2 / near.length - DS_arrMedian(vr)));
      sc[q] = Math.sqrt(eb * eb + 0.25 * spk * spk) + 0.05 * sig;
   }
   var np_ = nT * nN, A = new Float64Array(np_ * np_), rhs = new Float64Array(np_);
   for (i = 0; i < nc; i++) {
      var j0 = tb[i] * nN + jj[i], j1 = tb[i] * nN + Math.min(jj[i] + 1, nN - 1), wv = 1 / varc[i], a0 = 1 - ff[i], a1 = ff[i];
      A[j0 * np_ + j0] += wv * a0 * a0; A[j0 * np_ + j1] += wv * a0 * a1; A[j1 * np_ + j0] += wv * a0 * a1; A[j1 * np_ + j1] += wv * a1 * a1;
      rhs[j0] += wv * a0 * cm.med[i]; rhs[j1] += wv * a1 * cm.med[i];
   }
   var rows = [], sb = fwhm / 2.355;
   for (b = 0; b < nT; b++) {
      for (q = 0; q < nN; q++) rows.push({ idx: [b * nN + q], val: [1 / sc[q]] });
      for (q = 0; q < nN - 2; q++) {
         var sd = 0.5 * Math.max(sc[q], sc[q + 1], sc[q + 2]);
         rows.push({ idx: [b * nN + q, b * nN + q + 1, b * nN + q + 2], val: [1 / sd, -2 / sd, 1 / sd] });
      }
   }
   for (q = 0; q < nN; q++) {
      var sdt = sc[q] * Math.min(1, 1 / (sb * sb));
      for (b = 0; b < nT - 2; b++) rows.push({ idx: [b * nN + q, (b + 1) * nN + q, (b + 2) * nN + q], val: [1 / sdt, -2 / sdt, 1 / sdt] });
   }
   DS_addRowsNormal(A, np_, rows);
   var sol = DS_solveSPD(A, np_, rhs), C = [], sco = [];
   for (b = 0; b < nT; b++) { var row = []; for (q = 0; q < nN; q++) row.push(sol[b * nN + q]); C.push(row); }
   for (q = 0; q < nN; q++) sco.push(sc[q] / sig);
   return { cx: cx, cy: cy, ang: ang, nodes: nodes, C: C, prior_sd_sigma: sco };
}
function DS_stubsEval(S, x, y, inner) {
   var nodes = S.nodes, nN = nodes.length, C = S.C, nT = C.length, TW = DS_STUBS.TW, QR = DS_STUBS.QR;
   var u0 = S.ang * Math.PI / 180, dx = x - S.cx, dy = y - S.cy, rho = dx * Math.cos(u0) + dy * Math.sin(u0), t = -dx * Math.sin(u0) + dy * Math.cos(u0);
   if (Math.abs(t) > TW + 0.5) return 0;
   var scale = 1;
   if (inner && rho >= inner[0] && rho < nodes[0]) { scale = Math.pow(nodes[0] / rho, inner[1]); rho = nodes[0]; }
   if (rho < nodes[0]) return 0;
   var u = Math.log(Math.max(rho, 1e-3) / nodes[0]) / Math.log(QR);
   var fade = DS_clip(1 - (u - (nN - 1)), 0, 1) * DS_clip((TW + 0.5 - Math.abs(t)) / 3.0, 0, 1);
   if (fade <= 0) return 0;
   var uu = DS_clip(u, 0, nN - 1 - 1e-9), j = Math.floor(uu), f = uu - j, j1 = Math.min(j + 1, nN - 1);
   var tf = DS_clip(t + TW, 0, nT - 1 - 1e-9), t0 = Math.floor(tf), g = tf - t0, t1 = Math.min(t0 + 1, nT - 1);
   var v0 = (1 - f) * C[t0][j] + f * C[t0][j1], v1 = (1 - f) * C[t1][j] + f * C[t1][j1];
   return ((1 - g) * v0 + g * v1) * fade * scale;
}

// ---------------------------------------------------------------------------
// Spike tables for the fit (prototype spikemix.py): band-averaged vane diffraction (raw), blurred by the spike kernel
// (base), then mixed over the angles of the subs or over Gaussian angle clusters.  Small LRU caches keyed like the
// prototype's (widths to 1 nm, plate spacing to 0.1 um, kernel to 1e-4 px, angles to 1e-4 deg), so that a finite-difference
// step on one parameter rebuilds only the tables it changes.
// opt: {F, pix, D, eps, lam: [nm, nm], rmax (table half-length, px), kind ('full' = two vane halves with their own
// widths, 'centred' = one width)}.
// ---------------------------------------------------------------------------
function DS_cacheGet(c, key) {
   for (var i = 0; i < c.length; i++) if (c[i].k === key) { var e = c.splice(i, 1)[0]; c.push(e); return e.v; }
   return null;
}
function DS_cachePut(c, key, v, max) { c.push({ k: key, v: v }); while (c.length > max) c.shift(); return v; }
function DS_SpikeTables(opt) {
   this.opt = opt; this.raw = []; this.blur = []; this.mix = []; this.lams = []; this.wts = []; this.nBuilt = 0;
   for (var k = 0; k < 15; k++) { this.lams.push((opt.lam[0] + (opt.lam[1] - opt.lam[0]) * k / 14) * 1e-9); this.wts.push(1); }
}
DS_SpikeTables.prototype.wkey = function (w, sep) {
   var s = [], i;
   for (i = 0; i < w.length; i++) s.push(Math.round(w[i] * 1e6));
   return s.join(',') + '|' + Math.round(sep * 1e7);
};
DS_SpikeTables.prototype.rawTab = function (w, sep) {
   var key = this.wkey(w, sep), T = DS_cacheGet(this.raw, key), o = this.opt, i;
   if (T) return T;
   var mm = [];
   for (i = 0; i < w.length; i++) mm.push(w[i] * 1e-3);
   var mem = DS_vaneMembers(o.D, o.eps, w.length > 1 ? 'full' : (o.kind === 'radial' ? 'radial' : 'centred'), mm, sep);
   this.nBuilt++;
   return DS_cachePut(this.raw, key, DS_spikeTable({ members: mem, F: o.F, pix: o.pix, D: o.D, eps: o.eps, lams: this.lams, wts: this.wts,
                                                       rmax: o.rmax, tmax: 64, dr: 1, dt: 0.5 }), 6);
};
DS_SpikeTables.prototype.base = function (w, sep, ker) {
   var key = this.wkey(w, sep) + '|' + Math.round(ker[0] * 1e4) + ',' + Math.round(ker[1] * 1e4), T = DS_cacheGet(this.blur, key);
   if (T) return T;
   return DS_cachePut(this.blur, key, DS_blurTable(this.rawTab(w, sep), ker[0], ker[1], 64), 8);
};
// deltas rounded to 1e-4 deg and merged (weights summed, then normalised), as in the prototype.
DS_SpikeTables.prototype.mixed = function (w, sep, ker, deltas, weights) {
   var ud = [], uw = [], i, j, s = 0;
   for (i = 0; i < deltas.length; i++) {
      var d = Math.round(deltas[i] * 1e4) / 1e4, at = -1;
      for (j = 0; j < ud.length; j++) if (ud[j] === d) { at = j; break; }
      if (at < 0) { ud.push(d); uw.push(weights[i]); } else uw[at] += weights[i];
   }
   for (i = 0; i < uw.length; i++) s += uw[i];
   var parts = [];
   for (i = 0; i < ud.length; i++) { uw[i] /= s; parts.push(ud[i] + ':' + Math.round(uw[i] * 1e6)); }
   var key = this.wkey(w, sep) + '|' + Math.round(ker[0] * 1e4) + ',' + Math.round(ker[1] * 1e4) + '|' + parts.join(';');
   var T = DS_cacheGet(this.mix, key);
   if (T) return T;
   return DS_cachePut(this.mix, key, DS_mixTable(this.base(w, sep, ker), ud, uw), 24);
};
DS_SpikeTables.prototype.cluster = function (w, sep, ker, mu, s) {
   if (s < 2e-3) return this.mixed(w, sep, ker, [mu], [1]);
   var d = [], k;
   for (k = 0; k < 9; k++) d.push(mu + s * DS_GH9.x[k]);
   return this.mixed(w, sep, ker, d, DS_GH9.w);
};
// Per spike direction: list of {ang (deg), wt (relative amplitude times cluster weight), T}.
// dirs[g] = {angle, w: [mm] or [mmA, mmB], amp, mix: {type: 'subs', deltas, weights} | {type: 'clusters', mu, s, wt}}
DS_SpikeTables.prototype.components = function (dirs, ker, sep) {
   var out = [], g, c;
   for (g = 0; g < dirs.length; g++) {
      var d = dirs[g], mx = d.mix, lst = [];
      if (mx.type === 'subs') lst.push({ ang: d.angle, wt: d.amp, T: this.mixed(d.w, sep, ker, mx.deltas, mx.weights) });
      else for (c = 0; c < mx.mu.length; c++) lst.push({ ang: d.angle, wt: d.amp * mx.wt[c], T: this.cluster(d.w, sep, ker, mx.mu[c], mx.s[c]) });
      out.push(lst);
   }
   return out;
};
// Spike model of one star (amplitude amp, centre cx, cy) at pixels xs, ys -> out.
function DS_spikesAt(comps, amp, cx, cy, xs, ys, out) {
   var N = xs.length, i, g, c;
   for (i = 0; i < N; i++) out[i] = 0;
   for (g = 0; g < comps.length; g++) for (c = 0; c < comps[g].length; c++) {
      var cp = comps[g][c], u = cp.ang * Math.PI / 180, cu = Math.cos(u), su = Math.sin(u), T = cp.T, wt = cp.wt;
      var r0 = T.r0, t0 = T.t0, dr = T.dr, dt = T.dt, nr = T.nr, nt = T.nt, D = T.data;
      for (i = 0; i < N; i++) {
         var dx = xs[i] - cx, dy = ys[i] - cy, x = (dx * cu + dy * su - r0) / dr, y = (-dx * su + dy * cu - t0) / dt;
         if (x < 0 || y < 0 || x > nr - 1 || y > nt - 1) continue;
         var x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0, x1 = x0 + 1 < nr ? x0 + 1 : x0, y1 = y0 + 1 < nt ? y0 + 1 : y0;
         out[i] += wt * ((1 - fx) * ((1 - fy) * D[x0 * nt + y0] + fy * D[x0 * nt + y1]) + fx * ((1 - fy) * D[x1 * nt + y0] + fy * D[x1 * nt + y1]));
      }
   }
   for (i = 0; i < N; i++) out[i] *= amp;
}

// ---------------------------------------------------------------------------
// Pixel set of one star for the joint fit (prototype fitjoint.py).  On a square patch of half-size Rp = min(max(R, 250),
// rmaxHalo) around the star: radial median profile of the data minus the starting spike model (annulus rin..Rp, 1-px rings,
// >= 8 samples, gaps interpolated, 5-ring running median) -> starting halo h0 at the nodes and the local sky; field stars
// = 3x3 mean above the profile by 3 sigma + half the halo, outside the spike corridors, grown by 3 px (cross); saturated
// pixels (>= 0.98) grown by 2 px.  Kept pixels sampled with density 250/r in the corridors (|t| <= T(|rho|) + 4,
// T(r) = min(56, 3 fwhm + 0.035 r)) and 40/r elsewhere (random, seeded).
// ---------------------------------------------------------------------------
function DS_jointPatchRect(cx, cy, Rp, W, H) {
   return { x0: Math.floor(Math.max(0, cx - Rp)), x1: Math.floor(Math.min(W, cx + Rp + 1)), y0: Math.floor(Math.max(0, cy - Rp)), y1: Math.floor(Math.min(H, cy + Rp + 1)) };
}
// Deterministic uniform generator in (0, 1): Park-Miller minimal standard (exact in double precision, ES5).
function DS_rng(seed) {
   var s = ((Math.abs(Math.floor(seed)) * 69069 + 12345) % 2147483646) + 1, i;
   for (i = 0; i < 16; i++) s = (s * 16807) % 2147483647;
   return function () { s = (s * 16807) % 2147483647; return (s - 1) / 2147483646; };
}
// 3x3 box mean with mirrored edges (scipy uniform_filter, mode 'reflect').
function DS_box3(E, w, h) {
   var tmp = new Float64Array(w * h), out = new Float64Array(w * h), x, y;
   for (y = 0; y < h; y++) {
      var o = y * w;
      for (x = 0; x < w; x++) tmp[o + x] = (E[o + (x > 0 ? x - 1 : 0)] + E[o + x] + E[o + (x < w - 1 ? x + 1 : w - 1)]) / 3;
   }
   for (y = 0; y < h; y++) {
      var ym = (y > 0 ? y - 1 : 0) * w, yp = (y < h - 1 ? y + 1 : h - 1) * w, oo = y * w;
      for (x = 0; x < w; x++) out[oo + x] = (tmp[ym + x] + tmp[oo + x] + tmp[yp + x]) / 3;
   }
   return out;
}
// Binary dilation with the 4-neighbour cross, 'iter' times, outside = false (scipy binary_dilation).
function DS_dilateCross(M, w, h, iter) {
   var a = new Uint8Array(M), b = new Uint8Array(w * h), x, y, it;
   for (it = 0; it < iter; it++) {
      for (y = 0; y < h; y++) for (x = 0; x < w; x++) {
         var i = y * w + x;
         b[i] = (a[i] || (x > 0 && a[i - 1]) || (x < w - 1 && a[i + 1]) || (y > 0 && a[i - w]) || (y < h - 1 && a[i + w])) ? 1 : 0;
      }
      var t = a; a = b; b = t;
   }
   return a;
}
// A: patch data (row-major, w x h, origin x0, y0); star: {cx, cy, rin, R}; axes: spike directions (deg); fw: star fwhm;
// spike: {comps, amp, cx, cy} (starting spike model); Rp: halo radius; nodes: halo nodes; seed: sampling seed.
// Returns {x, y, d, cx, cy, nodes, h0, Rp, sky0, masked (fraction of the annulus), nCor (kept corridor pixels)}; with wantMask
// also mask (patch: 1 = usable corridor pixel, 2 = usable pixel elsewhere, 0 = not used) and expected (expected sample size).
function DS_jointPixelSet(A, w, h, x0, y0, star, axes, fw, sig, spike, Rp, nodes, seed, wantMask) {
   var N = w * h, cx = star.cx, cy = star.cy, rin = star.rin, R = star.R, i, x, y, q, g;
   var E = new Float64Array(N), rr = new Float64Array(N), cor = new Uint8Array(N), xs = new Float64Array(w), ys = new Float64Array(w), ms = new Float64Array(w);
   var cu = [], su = [];
   for (g = 0; g < axes.length; g++) { cu.push(Math.cos(axes[g] * Math.PI / 180)); su.push(Math.sin(axes[g] * Math.PI / 180)); }
   for (y = 0; y < h; y++) {
      for (x = 0; x < w; x++) { xs[x] = x0 + x; ys[x] = y0 + y; }
      DS_spikesAt(spike.comps, spike.amp, spike.cx, spike.cy, xs, ys, ms);
      for (x = 0; x < w; x++) {
         i = y * w + x;
         var dx = x0 + x - cx, dy = y0 + y - cy;
         rr[i] = Math.sqrt(dx * dx + dy * dy); E[i] = A[i] - ms[x];
         for (g = 0; g < axes.length; g++) {
            var rho = Math.abs(dx * cu[g] + dy * su[g]), t = Math.abs(-dx * su[g] + dy * cu[g]);
            if (rho <= R && t <= Math.min(56, 3 * fw + 0.035 * rho) + 4) { cor[i] = 1; break; }
         }
      }
   }
   // radial median profile over the annulus
   var np_ = Math.floor(Rp) + 2, cnt = new Int32Array(np_ + 1), nann = 0;
   for (i = 0; i < N; i++) if (rr[i] >= rin && rr[i] <= Rp) { cnt[Math.floor(rr[i]) + 1]++; nann++; }
   for (q = 0; q < np_; q++) cnt[q + 1] += cnt[q];
   var pos = new Int32Array(cnt), vals = new Float64Array(nann), scratch = new Float64Array(nann), prof = new Float64Array(np_), ok = [];
   for (i = 0; i < N; i++) if (rr[i] >= rin && rr[i] <= Rp) vals[pos[Math.floor(rr[i])]++] = E[i];
   for (q = 0; q < np_; q++) {
      var n = cnt[q + 1] - cnt[q];
      if (n >= 8) { prof[q] = DS_median(vals, cnt[q], n, scratch); ok.push(q); } else prof[q] = NaN;
   }
   if (ok.length === 0) throw new Error('DS_jointPixelSet: empty annulus');
   for (q = 0; q < np_; q++) if (!(prof[q] === prof[q])) {
      var lo = -1, hi = -1;
      for (var s = 0; s < ok.length; s++) { if (ok[s] < q) lo = ok[s]; else { hi = ok[s]; break; } }
      prof[q] = lo < 0 ? prof[hi] : (hi < 0 ? prof[lo] : prof[lo] + (prof[hi] - prof[lo]) * (q - lo) / (hi - lo));
   }
   var pm = new Float64Array(np_), win = new Float64Array(5);
   for (q = 0; q < np_; q++) {
      for (s = 0; s < 5; s++) win[s] = prof[Math.min(np_ - 1, Math.max(0, q + s - 2))];
      pm[q] = DS_median(win, 0, 5, new Float64Array(5));
   }
   var a0 = Math.floor(0.9 * Rp), a1 = Math.floor(Rp), sky0 = DS_median(pm, a0, a1 - a0, new Float64Array(a1 - a0));
   // field stars and saturation
   var sm = DS_box3(E, w, h), st = new Uint8Array(N), sat = new Uint8Array(N);
   for (i = 0; i < N; i++) {
      var bgs = pm[Math.min(Math.floor(rr[i]), np_ - 1)];
      st[i] = (!cor[i] && (sm[i] - bgs) > 3 * sig + 0.5 * Math.max(bgs - sky0, 0)) ? 1 : 0;
      sat[i] = A[i] >= 0.98 ? 1 : 0;
   }
   st = DS_dilateCross(st, w, h, 3); sat = DS_dilateCross(sat, w, h, 2);
   var rnd = DS_rng(seed), ox = [], oy = [], od = [], nmask = 0, ncor = 0, mask = wantMask ? new Uint8Array(N) : null, expct = 0;
   for (i = 0; i < N; i++) {
      var u01 = rnd();
      if (!(rr[i] >= rin && rr[i] <= Rp)) continue;
      if (st[i]) nmask++;
      if (sat[i] || st[i]) continue;
      var dens = Math.min(1, (cor[i] ? 250 : 40) / Math.max(rr[i], 1));
      if (mask) mask[i] = cor[i] ? 1 : 2;
      expct += dens;
      if (u01 < dens) { ox.push(x0 + i % w); oy.push(y0 + Math.floor(i / w)); od.push(A[i]); if (cor[i]) ncor++; }
   }
   var h0 = [];
   for (q = 0; q < nodes.length; q++) {
      var f = nodes[q], j = Math.floor(f);
      h0.push((j >= np_ - 1 ? pm[np_ - 1] : pm[j] + (pm[j + 1] - pm[j]) * (f - j)) - sky0);
   }
   return { x: new Float64Array(ox), y: new Float64Array(oy), d: new Float64Array(od), cx: cx, cy: cy, nodes: nodes, h0: h0, Rp: Rp, sky0: sky0,
            masked: nmask / nann, nCor: ncor, mask: mask, expected: expct };
}

// ---------------------------------------------------------------------------
// Joint nonlinear fit of spikes and halos (prototype fitjoint.py).
// Model at a pixel of star k:  d = sky plane + halo_k(r, phi) + spikes_k(physics).
//   Nonlinear parameters (layout of the prototype):  log amplitude per star (K), centre offset per star (2K), angle offset
//   per direction (G), vane width per direction (G), log relative amplitude of directions 1..G-1, kernel (fwhm, beta),
//   [second half-width per direction (two halves)], [plate spacing in mm (double vanes)], [clusters: offset, weight,
//   spread of the main and of the second cluster per direction (4G)].
//   Halo + sky plane: linear, solved exactly for every trial of the nonlinear parameters (variable projection) with the
//   smoothness / shrinkage prior of DS_haloPriorRows.
// Robustness: fixed Cauchy weights (scale 3) and noise sd sigma sqrt(1 + model / B) within a bounded Levenberg-Marquardt
// run; the weights are re-set from the fit between runs (outer loop).
// ---------------------------------------------------------------------------
function DS_jointLayout(K, G, two, fsep, clusters) {
   var L = { K: K, G: G, two: two, fsep: fsep, clusters: clusters }, o = 0;
   L.lga = o; o += K; L.cxy = o; o += 2 * K; L.dth = o; o += G; L.wg = o; o += G; L.cg = o; o += G - 1; L.ker = o; o += 2;
   L.wg2 = -1; if (two) { L.wg2 = o; o += G; }
   L.sep = -1; if (fsep) { L.sep = o; o += 1; }
   L.cl = -1; if (clusters) { L.cl = o; o += 4 * G; }
   L.n = o;
   return L;
}
// Bounds of the prototype; fw = star fwhm (px), sepmm = starting plate spacing (mm).
function DS_jointBounds(L, fw, sepmm) {
   var lb = [], ub = [], i, K = L.K, G = L.G;
   function put(n, lo, hi) { for (var q = 0; q < n; q++) { lb.push(lo); ub.push(hi); } }
   put(K, -30, 30); put(2 * K, -2.5, 2.5); put(G, -1.5, 1.5); put(G, 0.3, 6.0); put(G - 1, -2.0, 2.0);
   lb.push(2.0); ub.push(4 * fw); lb.push(1.3); ub.push(20.0);
   if (L.two) put(G, 0.3, 6.0);
   if (L.fsep) { lb.push(sepmm * 0.7); ub.push(sepmm * 1.3); }
   if (L.clusters) { put(G, -2.0, 2.0); put(G, 0, 0.5); put(G, 0, 1.0); put(G, 0, 1.0); }
   for (i = 0; i < lb.length; i++) if (lb[i] > ub[i]) throw new Error('DS_jointBounds: empty range for parameter ' + i);
   return { lb: lb, ub: ub };
}
// Directions, kernel and plate spacing (m) from a parameter vector.  prob: {ref[], deltas[][], weights[], sep}.
function DS_jointDirs(L, p, prob) {
   var dirs = [], g, G = L.G;
   for (g = 0; g < G; g++) {
      var mix;
      if (L.clusters) mix = { type: 'clusters', mu: [0, p[L.cl + g]], s: [p[L.cl + 2 * G + g], p[L.cl + 3 * G + g]], wt: [1 - p[L.cl + G + g], p[L.cl + G + g]] };
      else mix = { type: 'subs', deltas: prob.deltas[g], weights: prob.weights };
      dirs.push({ angle: prob.ref[g] + p[L.dth + g], w: L.two ? [p[L.wg + g], p[L.wg2 + g]] : [p[L.wg + g]], amp: g === 0 ? 1 : Math.exp(p[L.cg + g - 1]), mix: mix });
   }
   return { dirs: dirs, ker: [p[L.ker], p[L.ker + 1]], sep: L.fsep ? p[L.sep] * 1e-3 : prob.sep };
}

// Pixel set of one star for the fit: x, y, d (data), halo centre cx, cy, nodes, initial halo h0 at the nodes.
// Precomputes the hat position and the angle of every pixel; the prior rows; work arrays.
function DS_jointPrepSet(S, Q, mmax, sig, curv, ridge) {
   var N = S.x.length, n = S.nodes.length, i, lq = Math.log(Q);
   S.N = N; S.n = n; S.mmax = mmax; S.nc = DS_haloNcols(n, mmax);
   S.hj = new Int32Array(N); S.hf = new Float64Array(N); S.c1 = new Float64Array(N); S.s1 = new Float64Array(N);
   S.dx = new Float64Array(N); S.dy = new Float64Array(N);
   for (i = 0; i < N; i++) {
      var dx = S.x[i] - S.cx, dy = S.y[i] - S.cy, r = Math.sqrt(dx * dx + dy * dy), ph = Math.atan2(dy, dx);
      var u = DS_clip(Math.log(Math.max(r, 1e-3) / S.nodes[0]) / lq, 0, n - 1 - 1e-9), j = Math.floor(u);
      S.hj[i] = j; S.hf[i] = u - j; S.c1[i] = Math.cos(ph); S.s1[i] = Math.sin(ph); S.dx[i] = dx / 1000; S.dy[i] = dy / 1000;
   }
   S.prior = DS_haloPriorRows(S.nodes, mmax, S.h0, sig, curv, ridge);
   S.nP = S.prior.length; S.m = new Float64Array(N); S.sw = new Float64Array(N);
   S.idx = new Int32Array(32); S.val = new Float64Array(32);
   return S;
}
// Halo design row of pixel i of a prepared set (same entries and order as DS_haloRow).
function DS_jointRow(S, i, idx, val) {
   var n = S.n, j = S.hj[i], f = S.hf[i], c1 = S.c1[i], s1 = S.s1[i], k = 0, m, off = n - 1, c = 1, s = 0, cn;
   if (j < n - 1) { idx[k] = j; val[k++] = 1 - f; }
   if (j + 1 < n - 1) { idx[k] = j + 1; val[k++] = f; }
   for (m = 1; m <= S.mmax; m++) {
      cn = c * c1 - s * s1; s = s * c1 + c * s1; c = cn;
      idx[k] = off + j; val[k++] = (1 - f) * c;
      if (j + 1 < n) { idx[k] = off + j + 1; val[k++] = f * c; }
      off += n;
      idx[k] = off + j; val[k++] = (1 - f) * s;
      if (j + 1 < n) { idx[k] = off + j + 1; val[k++] = f * s; }
      off += n;
   }
   idx[k] = off; val[k++] = 1; idx[k] = off + 1; val[k++] = S.dx[i]; idx[k] = off + 2; val[k++] = S.dy[i];
   return k;
}
// Cholesky factor of sum_i w_i row_i row_i^T + P^T P  (w: per-pixel weights 1/sd^2 times the robust weight).
function DS_jointNormalChol(S, w, rhsOf) {
   var nc = S.nc, A = new Float64Array(nc * nc), rhs = new Float64Array(nc), idx = S.idx, val = S.val, i, a, b;
   DS_addRowsNormal(A, nc, S.prior);
   for (i = 0; i < S.N; i++) {
      var k = DS_jointRow(S, i, idx, val), wi = w[i];
      for (a = 0; a < k; a++) {
         var ia = idx[a] * nc, va = val[a] * wi;
         if (rhsOf) rhs[idx[a]] += va * rhsOf[i];
         for (b = 0; b < k; b++) A[ia + idx[b]] += va * val[b];
      }
   }
   return { L: DS_cholesky(A, nc), rhs: rhs };
}
function DS_jointHaloAt(S, beta, out) {
   var idx = S.idx, val = S.val, i, a;
   for (i = 0; i < S.N; i++) { var k = DS_jointRow(S, i, idx, val), s = 0; for (a = 0; a < k; a++) s += beta[idx[a]] * val[a]; out[i] = s; }
}
// Robust weights of a set (prototype set_weights): first pass (beta null): 5 IRLS steps of the halo alone with the
// spikes held; later passes: from the fitted halo.  Leaves S.sw = sqrt(w)/sd and S.chol; returns [down-weighted fraction,
// robust z spread].
function DS_jointSetWeights(S, m, beta, sig, B) {
   var N = S.N, i, it, sd = new Float64Array(N), wgt = new Float64Array(N), hal = new Float64Array(N), w = new Float64Array(N), e = new Float64Array(N), z = new Float64Array(N);
   for (i = 0; i < N; i++) e[i] = S.d[i] - m[i];
   function update(b) {
      DS_jointHaloAt(S, b, hal); var sky = b[S.nc - 3];
      for (i = 0; i < N; i++) {
         sd[i] = sig * Math.sqrt(1 + Math.max(m[i] + hal[i] - sky, 0) / B);
         z[i] = (e[i] - hal[i]) / sd[i]; var q = z[i] / 3; wgt[i] = 1 / (1 + q * q);
      }
   }
   if (!beta) {
      for (i = 0; i < N; i++) { sd[i] = sig * Math.sqrt(1 + Math.max(m[i], 0) / B); wgt[i] = 1; }
      for (it = 0; it < 5; it++) {
         for (i = 0; i < N; i++) w[i] = wgt[i] / (sd[i] * sd[i]);
         var ch = DS_jointNormalChol(S, w, e);
         update(DS_cholSolve(ch.L, S.nc, ch.rhs));
      }
   } else update(beta);
   var down = 0, az = new Float64Array(N);
   for (i = 0; i < N; i++) { S.sw[i] = Math.sqrt(wgt[i]) / sd[i]; w[i] = S.sw[i] * S.sw[i]; if (wgt[i] < 0.5) down++; az[i] = Math.abs(z[i]); }
   S.chol = DS_jointNormalChol(S, w, null).L;
   return [down / N, 1.4826 * DS_median(az, 0, N, new Float64Array(N))];
}
// Variable-projection residual of a set for spike values m: r = [sw (d - m - X beta); P beta], beta the exact
// weighted least-squares halo.  Writes r (length N + nP), returns beta.
function DS_jointResid(S, m, r) {
   var N = S.N, nc = S.nc, idx = S.idx, val = S.val, rhs = new Float64Array(nc), i, a, q;
   for (i = 0; i < N; i++) {
      var yi = S.sw[i] * (S.d[i] - m[i]), k = DS_jointRow(S, i, idx, val), sy = S.sw[i] * yi;
      r[i] = yi;
      for (a = 0; a < k; a++) rhs[idx[a]] += sy * val[a];
   }
   var beta = DS_cholSolve(S.chol, nc, rhs);
   for (i = 0; i < N; i++) {
      var kk = DS_jointRow(S, i, idx, val), s = 0;
      for (a = 0; a < kk; a++) s += beta[idx[a]] * val[a];
      r[i] -= S.sw[i] * s;
   }
   for (q = 0; q < S.nP; q++) {
      var row = S.prior[q], v = 0;
      for (a = 0; a < row.idx.length; a++) v += row.val[a] * beta[row.idx[a]];
      r[N + q] = v;
   }
   return beta;
}

// The joint fit.  prob: {
//    optics: {F, pix, D, eps, lam: [nm, nm], rmax, kind}, sep (m, start), ref[] (reference angles, deg), deltas[][] and
//    weights[] (subs mode), two, fsep, clusters (booleans), B (sky), sig (noise sd), stars: [{x, y}],
//    sets: [{x, y, d, cx, cy, nodes, h0}], Q, mmax, curv, ridge, p0, lb, ub }
// opt: {outer (2 runs at least), outerMax (= outer; more runs while a run lowers its cost by more than outerTol, 2e-4: from a
// crude start each run can stop on ftol part way along a long curved valley, and re-weighting restarts the walk), moveTol
// (when given, replaces outerTol: more runs while the last run moved the spike model, at the 99th percentile of the fit
// pixels where it exceeds the noise, by more than moveTol local noise sd), maxEval (30 trial evaluations per run), ftol
// (1e-8), log (function), abort (function -> true to stop)}
// Returns {p, cost, betas, dirs, ker, sep, stars: [{cx, cy, amp}], runs: [...], tables}.
function DS_jointFit(prob, opt) {
   opt = opt || {};
   var log = opt.log || function () {}, NOUT = opt.outer === undefined ? 2 : opt.outer, maxEval = opt.maxEval || 30, ftol = opt.ftol || 1e-8;
   var NMAX = Math.max(NOUT, opt.outerMax === undefined ? NOUT : opt.outerMax), otol = opt.outerTol === undefined ? 2e-4 : opt.outerTol;
   var K = prob.stars.length, G = prob.ref.length, L = DS_jointLayout(K, G, !!prob.two, !!prob.fsep, !!prob.clusters), np_ = L.n;
   if (prob.p0.length !== np_) throw new Error('DS_jointFit: ' + prob.p0.length + ' start parameters, layout needs ' + np_);
   var tabs = prob.tables || new DS_SpikeTables(prob.optics), sig = prob.sig, B = prob.B, k, i, j, a, b;
   var sets = prob.sets, lb = prob.lb, ub = prob.ub, p = [];
   for (i = 0; i < np_; i++) p.push(DS_clip(prob.p0[i], lb[i] + 1e-9, ub[i] - 1e-9));
   for (k = 0; k < K; k++) if (!sets[k].hj) DS_jointPrepSet(sets[k], prob.Q, prob.mmax, sig, prob.curv, prob.ridge);
   function compsOf(pp) { var u = DS_jointDirs(L, pp, prob); return tabs.components(u.dirs, u.ker, u.sep); }
   function spikes(k, pp, comps, out) {
      DS_spikesAt(comps, Math.exp(pp[L.lga + k]), prob.stars[k].x + pp[L.cxy + 2 * k], prob.stars[k].y + pp[L.cxy + 2 * k + 1], sets[k].x, sets[k].y, out);
   }
   // residuals of the stars in 'which' at pp -> {r: [Float64Array per star], betas, cost}
   function evaluate(pp, which, r) {
      var comps = compsOf(pp), betas = [], cost = 0;
      for (var q = 0; q < which.length; q++) {
         var kk = which[q], S = sets[kk];
         spikes(kk, pp, comps, S.m);
         betas[kk] = DS_jointResid(S, S.m, r[kk]);
         for (var ii = 0; ii < r[kk].length; ii++) cost += r[kk][ii] * r[kk][ii];
      }
      return { betas: betas, cost: 0.5 * cost };
   }
   var all = [], rbuf = [], rtry = [], rfd = [];
   for (k = 0; k < K; k++) { all.push(k); rbuf.push(new Float64Array(sets[k].N + sets[k].nP)); rtry.push(new Float64Array(sets[k].N + sets[k].nP)); rfd.push(new Float64Array(sets[k].N + sets[k].nP)); }
   var betas = null, runs = [], cur = null, owner = [], glob = [];
   for (i = 0; i < np_; i++) {
      if (i < L.cxy) owner.push(i - L.lga); else if (i < L.dth) owner.push((i - L.cxy) >> 1); else { owner.push(-1); glob.push(i); }
   }
   var NG = glob.length, prevM = null, mtol = opt.moveTol;
   // how far the spike model moved since the previous call, in local noise sd (sky plus the spike's photon noise), over
   // the fit pixels where the model exceeds the noise: {p99, max, n}; null on the first call
   function modelMove() {
      var comps = compsOf(p), now = [], k2, i2, tot = 0, cnt = 0, mx = 0, out = null;
      for (k2 = 0; k2 < K; k2++) { var mk = new Float64Array(sets[k2].N); spikes(k2, p, comps, mk); now.push(mk); tot += sets[k2].N; }
      if (prevM) {
         var z = new Float64Array(tot);
         for (k2 = 0; k2 < K; k2++) for (i2 = 0; i2 < sets[k2].N; i2++) {
            var top = Math.max(now[k2][i2], prevM[k2][i2]);
            if (!(top > sig)) continue;
            var v = Math.abs(now[k2][i2] - prevM[k2][i2]) / (sig * Math.sqrt(1 + top / B));
            z[cnt++] = v; if (v > mx) mx = v;
         }
         out = { p99: cnt ? DS_select(z, cnt, Math.floor(0.99 * (cnt - 1))) : 0, max: mx, n: cnt };
      }
      prevM = now;
      return out;
   }
   modelMove();
   for (var outer = 0; outer <= NOUT; outer++) {
      var comps0 = compsOf(p), st = [];
      for (k = 0; k < K; k++) { spikes(k, p, comps0, sets[k].m); st.push(DS_jointSetWeights(sets[k], sets[k].m, betas ? betas[k] : null, sig, B)); }
      log('outer ' + outer + ': weights set (down-weighted fraction / robust z-spread per star: ' + st.map(function (v) { return v[0].toFixed(3) + '/' + v[1].toFixed(2); }).join(', ') + ')');
      if (outer === NOUT) break;
      // ---- bounded Levenberg-Marquardt (Marquardt scaling, active bounds frozen, steps projected on the box)
      var t0 = Date.now(), nfev = 1, njev = 0, lam = 1e-3, nu = 2, nrej = 0, Dsc = new Float64Array(np_), stop = '';
      cur = evaluate(p, all, rbuf);
      var c0 = cur.cost;
      while (!stop) {
         // finite-difference Jacobian: global parameters for every star (columns kept per star), star parameters for
         // their own star only; J^T J and J^T r accumulated per star
         var JTJ = new Float64Array(np_ * np_), g = new Float64Array(np_), colG = [], h = new Float64Array(np_);
         for (k = 0; k < K; k++) { colG.push([]); }
         for (j = 0; j < np_; j++) {
            var hj = 1e-3 * (p[j] >= 0 ? 1 : -1) * Math.max(1, Math.abs(p[j]));
            if (p[j] + hj > ub[j] || p[j] + hj < lb[j]) hj = -hj;
            h[j] = hj;
         }
         for (var q = 0; q < NG; q++) {
            j = glob[q]; var pp = DS_copy(p); pp[j] += h[j];
            evaluate(pp, all, rfd);
            for (k = 0; k < K; k++) {
               var col = new Float32Array(rfd[k].length), rb = rbuf[k];
               for (i = 0; i < col.length; i++) col[i] = (rfd[k][i] - rb[i]) / h[j];
               colG[k].push(col);
            }
            if (opt.abort && opt.abort()) throw new Error('aborted');
         }
         for (k = 0; k < K; k++) {
            var own = [L.lga + k, L.cxy + 2 * k, L.cxy + 2 * k + 1], cols = [], ids = [], rk = rbuf[k], len = rk.length;
            for (a = 0; a < 3; a++) {
               var p2 = DS_copy(p); p2[own[a]] += h[own[a]];
               evaluate(p2, [k], rfd);
               var c2 = new Float64Array(len);
               for (i = 0; i < len; i++) c2[i] = (rfd[k][i] - rk[i]) / h[own[a]];
               cols.push(c2); ids.push(own[a]);
            }
            for (q = 0; q < NG; q++) { cols.push(colG[k][q]); ids.push(glob[q]); }
            for (a = 0; a < cols.length; a++) {
               var ca = cols[a], sg = 0;
               for (i = 0; i < len; i++) sg += ca[i] * rk[i];
               g[ids[a]] += sg;
               for (b = a; b < cols.length; b++) {
                  var cb = cols[b], s2 = 0;
                  for (i = 0; i < len; i++) s2 += ca[i] * cb[i];
                  JTJ[ids[a] * np_ + ids[b]] += s2; if (a !== b) JTJ[ids[b] * np_ + ids[a]] += s2;
               }
            }
            colG[k] = null;
         }
         njev++;
         for (j = 0; j < np_; j++) Dsc[j] = Math.max(Dsc[j], Math.sqrt(JTJ[j * np_ + j]));
         var free = [];
         for (j = 0; j < np_; j++) {
            var atLo = p[j] <= lb[j] + 1e-9 * Math.max(1, Math.abs(lb[j])) + 1e-12, atHi = p[j] >= ub[j] - 1e-9 * Math.max(1, Math.abs(ub[j])) - 1e-12;
            if (Dsc[j] > 0 && !((atLo && g[j] > 0) || (atHi && g[j] < 0))) free.push(j);
         }
         var gmax = 0;
         for (a = 0; a < free.length; a++) gmax = Math.max(gmax, Math.abs(g[free[a]]) / Dsc[free[a]]);
         if (gmax < 1e-10 * Math.sqrt(2 * cur.cost + 1e-300)) { stop = 'gradient'; break; }
         // trial steps until the cost decreases
         var accepted = false;
         while (!accepted) {
            var nf = free.length, A = new Float64Array(nf * nf), rhs = new Float64Array(nf);
            for (a = 0; a < nf; a++) {
               for (b = 0; b < nf; b++) A[a * nf + b] = JTJ[free[a] * np_ + free[b]];
               A[a * nf + a] += lam * Dsc[free[a]] * Dsc[free[a]];
               rhs[a] = -g[free[a]];
            }
            var step = DS_solveSPD(A, nf, rhs), pt = DS_copy(p), dlt = new Float64Array(np_);
            for (a = 0; a < nf; a++) { var jj = free[a]; pt[jj] = DS_clip(p[jj] + step[a], lb[jj], ub[jj]); dlt[jj] = pt[jj] - p[jj]; }
            var pred = 0, quad = 0;
            for (a = 0; a < np_; a++) {
               if (dlt[a] === 0) continue;
               pred -= g[a] * dlt[a];
               for (b = 0; b < np_; b++) if (dlt[b] !== 0) quad += dlt[a] * JTJ[a * np_ + b] * dlt[b];
            }
            pred -= 0.5 * quad;
            var tr = evaluate(pt, all, rtry); nfev++;
            var ared = cur.cost - tr.cost, rho = pred > 0 ? ared / pred : -1;
            if (ared > 0) {
               accepted = true; p = pt; cur = tr; var sw_ = rbuf; rbuf = rtry; rtry = sw_;
               lam *= Math.max(1 / 3, 1 - Math.pow(2 * rho - 1, 3)); nu = 2;
               var xs = 0;
               for (a = 0; a < np_; a++) xs = Math.max(xs, Math.abs(dlt[a]) / (Math.abs(p[a]) + 1e-3));
               if (ared < ftol * cur.cost) stop = 'ftol';
               else if (xs < 1e-8) stop = 'xtol';
               nrej = 0;
            } else {
               lam *= nu; nu *= 2; nrej++;
               if (nrej >= 6 && !stop) stop = 'no decrease in 6 trials';   // at the optimum: steps below the tables' rounding
            }
            if (nfev >= maxEval && !stop) stop = 'evaluations';
            if (stop && !accepted) break;
            if (opt.abort && opt.abort()) throw new Error('aborted');
         }
      }
      betas = cur.betas;
      var u = DS_jointDirs(L, p, prob);
      var msg = '   fit ' + ((Date.now() - t0) / 1000).toFixed(0) + ' s, ' + nfev + ' evaluations, ' + njev + ' Jacobians, cost ' + cur.cost.toPrecision(7) + ' (start ' + c0.toPrecision(7) + ', stop: ' + stop + ') | widths ' +
                u.dirs.map(function (d) { return d.w.map(function (v) { return v.toFixed(3); }).join('/'); }).join(' ') + ' | kernel ' + u.ker[0].toFixed(2) + ' px beta ' + u.ker[1].toFixed(2);
      var mv = modelMove();
      log(msg + ' | spike model moved by ' + mv.p99.toFixed(2) + ' (99 %), ' + mv.max.toFixed(2) + ' (max) local noise sd');
      runs.push({ cost: cur.cost, start: c0, nfev: nfev, njev: njev, stop: stop, seconds: (Date.now() - t0) / 1000, move: mv });
      if (outer === NOUT - 1 && NOUT < NMAX) {
         if (mtol !== undefined) { if (mv.p99 > mtol) { NOUT++; log('   the spike model still moves by more than ' + mtol + ' noise sd: one more run'); } }
         else if (c0 - cur.cost > otol * cur.cost) { NOUT++; log('   cost still falling by ' + (100 * (c0 - cur.cost) / cur.cost).toFixed(3) + ' %: one more run'); }
      }
   }
   var fin = DS_jointDirs(L, p, prob), stars = [];
   for (k = 0; k < K; k++) stars.push({ cx: prob.stars[k].x + p[L.cxy + 2 * k], cy: prob.stars[k].y + p[L.cxy + 2 * k + 1], amp: Math.exp(p[L.lga + k]) });
   return { p: p, cost: cur ? cur.cost : NaN, betas: betas, dirs: fin.dirs, ker: fin.ker, sep: fin.sep, stars: stars, runs: runs, layout: L, tables: tabs };
}

// ---------------------------------------------------------------------------
// 1-D inversion (prototype fit1d.py): starting values of the joint fit from the spikes of the brightest stars.
// Per star and arm: the arm's angle is refined (+-1 deg in 0.05 deg steps) by the summed core-minus-sides metric on
// rin .. rin + 250 px; the metric (mean of the samples with |t| <= hc minus the median of those with |t| >= s0, in sigma,
// 9-sample running median along the arm) is measured from rin to rmax, and its noise 6 deg off the arm.  The vane width
// (and plate spacing of double vanes) is then fitted to all arms at once, with one amplitude per star.
// ---------------------------------------------------------------------------
// numpy.arange element for element: length ceil((stop - start) / step), values start + i * ((start + step) - start).
function DS_arange(start, stop, step) {
   var n = Math.max(0, Math.ceil((stop - start) / step)), d = (start + step) - start, out = new Float64Array(n), i;
   for (i = 0; i < n; i++) out[i] = start + i * d;
   return out;
}
// Bilinear sample of an image window img = {data, w, h, x0, y0} at global (x, y); NaN outside the window
// (scipy map_coordinates order 1, mode 'constant', cval NaN).  The window must cover the reach, or be cut by the image edge.
function DS_bilinear(img, x, y) {
   var u = x - img.x0, v = y - img.y0, w = img.w;
   if (!(u >= 0 && v >= 0 && u <= w - 1 && v <= img.h - 1)) return NaN;
   var i = Math.floor(u), j = Math.floor(v), fu = u - i, fv = v - j, D = img.data;
   if (i >= w - 1) { i = w - 2; fu = 1; }
   if (j >= img.h - 1) { j = img.h - 2; fv = 1; }
   var o = j * w + i;
   return (1 - fv) * ((1 - fu) * D[o] + fu * D[o + 1]) + fv * ((1 - fu) * D[o + w] + fu * D[o + w + 1]);
}
// Running median of a over 'size' samples (odd), edges repeated (scipy median_filter mode 'nearest').  nanAware: NaN where
// a is NaN, otherwise the median of the finite samples of the window.
function DS_runMedian(a, size, nanAware) {
   var n = a.length, h = (size - 1) >> 1, out = new Float64Array(n), buf = new Float64Array(size), sc = new Float64Array(size), i, j, m;
   for (i = 0; i < n; i++) {
      if (nanAware && !(a[i] === a[i])) { out[i] = NaN; continue; }
      m = 0;
      for (j = i - h; j <= i + h; j++) { var v = a[j < 0 ? 0 : (j >= n ? n - 1 : j)]; if (v === v) buf[m++] = v; }
      out[i] = DS_median(buf, 0, m, sc);
   }
   return out;
}
// Star centre (prototype fit1d.centre): on the (2r+1)^2 box around the integer position (x, y), weights
// max(c - 0.7 max c, 0) with c = data - bg; saturated radius r_sat = sqrt(#(c > 0.9 max c) / pi).
function DS_inv1dCentre(img, x, y, bg, r) {
   var i, j, v, mx = -Infinity, ix0 = Math.max(x - r, img.x0), ix1 = Math.min(x + r, img.x0 + img.w - 1);
   var iy0 = Math.max(y - r, img.y0), iy1 = Math.min(y + r, img.y0 + img.h - 1);
   for (j = iy0; j <= iy1; j++) for (i = ix0; i <= ix1; i++) { v = img.data[(j - img.y0) * img.w + (i - img.x0)] - bg; if (v > mx) mx = v; }
   var sw = 0, sx = 0, sy = 0, n9 = 0;
   for (j = iy0; j <= iy1; j++) for (i = ix0; i <= ix1; i++) {
      v = img.data[(j - img.y0) * img.w + (i - img.x0)] - bg;
      var wt = v - 0.7 * mx;
      if (wt > 0) { sw += wt; sx += wt * i; sy += wt * j; }
      if (v > 0.9 * mx) n9++;
   }
   return { cx: sx / sw, cy: sy / sw, rs: Math.sqrt(n9 / Math.PI) };
}
// Core-minus-sides metric along one arm (prototype fit1d.metric) at distances rho from (x0, y0), direction ang (deg):
// samples at (x0 + rho cos - t sin, y0 + rho sin + t cos) for t in tg; per rho, mean of the finite core samples minus the
// median of the finite side samples, over sig; then the 9-sample running median.
function DS_inv1dMetric(img, x0, y0, ang, rho, tg, isCore, isSide, sig) {
   var u = ang * Math.PI / 180, ex = Math.cos(u), ey = Math.sin(u), nr = rho.length, nt = tg.length, m = new Float64Array(nr);
   var side = new Float64Array(nt), sc = new Float64Array(nt), i, j;
   for (i = 0; i < nr; i++) {
      var R = rho[i], sumc = 0, nc = 0, ns = 0;
      for (j = 0; j < nt; j++) {
         if (!isCore[j] && !isSide[j]) continue;
         var T = tg[j], v = DS_bilinear(img, x0 + R * ex - T * ey, y0 + R * ey + T * ex);
         if (!(v === v)) continue;
         if (isCore[j]) { sumc += v; nc++; } else side[ns++] = v;
      }
      m[i] = (nc > 0 && ns > 0) ? (sumc / nc - DS_median(side, 0, ns, sc)) / sig : NaN;
   }
   return DS_runMedian(m, 9, true);
}
// Arm profiles of the brightest stars.  stars: [{x, y (integer peak position), img (window)}], brightest first;
// opt: {axes (deg, 0..180), fw (star fwhm, px), bg, sig, rmax, nst, log}.
// Returns {hc, s0, s1, stars: [{x, y, cx, cy, rs, rin, index, arms: [{ang, rho, d, nz}]}]}.
function DS_inv1dCollect(stars, opt) {
   var fw = opt.fw, hc = Math.max(1, 0.6 * fw), s0 = Math.max(3 * fw, 12), s1 = s0 + 20, log = opt.log || function () {};
   var tg = DS_arange(-s1, s1 + 0.01, 0.5), nt = tg.length, isCore = new Uint8Array(nt), isSide = new Uint8Array(nt), j, k, g, sd, q, i;
   for (j = 0; j < nt; j++) { isCore[j] = Math.abs(tg[j]) <= hc ? 1 : 0; isSide[j] = Math.abs(tg[j]) >= s0 ? 1 : 0; }
   var out = { hc: hc, s0: s0, s1: s1, stars: [] };
   for (k = 0; k < stars.length && out.stars.length < opt.nst; k++) {
      var s = stars[k], img = s.img, c = DS_inv1dCentre(img, s.x, s.y, opt.bg, 25);
      var rin = Math.max(2 * c.rs + 2 * fw, 4 * fw, 15), rho = DS_arange(rin, opt.rmax, 1.0), rhoA = DS_arange(rin, rin + 250, 2.0), arms = [];
      for (g = 0; g < opt.axes.length; g++) for (sd = 0; sd < 2; sd++) {
         var cand = DS_arange(opt.axes[g] + 180 * sd - 1.0, opt.axes[g] + 180 * sd + 1.0, 0.05), best = cand[0], bv = -Infinity;
         for (q = 0; q < cand.length; q++) {
            var ma = DS_inv1dMetric(img, c.cx, c.cy, cand[q], rhoA, tg, isCore, isSide, opt.sig), tot = 0;
            for (i = 0; i < ma.length; i++) if (ma[i] === ma[i]) tot += ma[i];
            if (tot > bv) { bv = tot; best = cand[q]; }
         }
         var m = DS_inv1dMetric(img, c.cx, c.cy, best, rho, tg, isCore, isSide, opt.sig);
         var off = DS_inv1dMetric(img, c.cx, c.cy, best + 6.0, rho, tg, isCore, isSide, opt.sig);
         for (i = 0; i < off.length; i++) off[i] = off[i] === off[i] ? Math.abs(off[i]) : 0;
         var nzr = DS_runMedian(off, 101, false), rr = [], dd = [], nn = [];
         for (i = 0; i < m.length; i++) if (m[i] === m[i]) { rr.push(rho[i]); dd.push(m[i]); nn.push(1.4826 * nzr[i] + 1e-3); }
         if (rr.length < 0.5 * m.length) continue;
         arms.push({ ang: best, rho: new Float64Array(rr), d: new Float64Array(dd), nz: new Float64Array(nn) });
      }
      if (arms.length === 0) { log('   star (' + c.cx.toFixed(1) + ', ' + c.cy.toFixed(1) + '): no usable arm'); continue; }
      out.stars.push({ x: s.x, y: s.y, cx: c.cx, cy: c.cy, rs: c.rs, rin: rin, index: k, arms: arms });
      log('   star (' + c.cx.toFixed(1) + ', ' + c.cy.toFixed(1) + ') saturated radius ' + c.rs.toFixed(1) + ' px, arm angles ' +
          arms.map(function (a) { return a.ang.toFixed(2); }).join(' '));
   }
   return out;
}
// Model of the metric for a vane width (and plate spacing), same physics as DS_spikeTable: when all plates of a direction
// have the same width, the band-averaged intensity is a sum over wavelengths of products a(rho) b(t) (plates along the arm,
// vane sides across it); each factor is blurred by the star's Moffat line-spread function (as DS_blurTable, zero outside
// the table), and the result reduced like the data: mean over |t| <= hc minus median over s0 <= |t| <= s1.
// o: {F, pix, D, eps, lam: [nm, nm], kind: 'full' | 'radial' | 'centred', rmax, fw, be, hc, s0, s1}
function DS_Inv1dModel(o) {
   var k, j, l;
   this.o = o; this.lams = []; this.A = Math.PI * o.D * o.D / 4 * (1 - o.eps * o.eps);
   for (k = 0; k < 15; k++) this.lams.push((o.lam[0] + (o.lam[1] - o.lam[0]) * k / 14) * 1e-9);
   var r0 = o.eps * o.D / 2, r1 = o.D / 2, L = r1 - r0, cc = (r0 + r1) / 2;
   var sides = o.kind === 'full' ? [cc, -cc] : (o.kind === 'radial' ? [cc] : [0]);
   var TB = o.s1 + 8 * o.fw + 1, tg = DS_arange(-TB, TB + 0.25, 0.5), nt = tg.length, R = o.rmax + 50;
   this.rg = DS_arange(-R, R + 0.5, 1.0); this.nr = this.rg.length;
   var kt = DS_moffatLSF(o.fw, o.be, 0.5, Math.min(TB, 8 * o.fw)), ht = (kt.length - 1) / 2;
   this.kr = DS_moffatLSF(o.fw, o.be, 1.0, 8 * o.fw);
   var core = [], side = [];
   for (j = 0; j < nt; j++) {
      var at = Math.abs(tg[j]);
      if (at <= o.hc + 1e-9) core.push(j);
      if (at >= o.s0 - 1e-9 && at <= o.s1 + 1e-9) side.push(j);
   }
   this.nS = side.length; this.cB = []; this.sB = [];
   var b = new Float64Array(nt), bb = new Float64Array(nt);
   for (l = 0; l < this.lams.length; l++) {
      var s = o.pix / (this.lams[l] * o.F);
      for (j = 0; j < nt; j++) {
         var eta = tg[j] * s, re = 0, im = 0, amp = L * DS_sinc(L * eta);
         for (k = 0; k < sides.length; k++) { var ph = -2 * Math.PI * sides[k] * eta; re += amp * Math.cos(ph); im += amp * Math.sin(ph); }
         b[j] = re * re + im * im;
      }
      for (j = 0; j < nt; j++) {
         var acc = 0, q0 = Math.max(-ht, -j), q1 = Math.min(ht, nt - 1 - j);
         for (k = q0; k <= q1; k++) acc += kt[k + ht] * b[j + k];
         bb[j] = acc;
      }
      var cm = 0;
      for (j = 0; j < core.length; j++) cm += bb[core[j]];
      this.cB.push(cm / core.length);
      var sv = new Float64Array(side.length);
      for (j = 0; j < side.length; j++) sv[j] = bb[side[j]];
      this.sB.push(sv);
   }
}
// Metric profile on the grid rg (rho = rg[i]) for width wmm and spacing sepmm (mm), computed for i >= iLo (NaN below).
DS_Inv1dModel.prototype.profile = function (wmm, sepmm, iLo) {
   var o = this.o, nr = this.nr, nS = this.nS, kr = this.kr, hr = (kr.length - 1) / 2, w = wmm * 1e-3, sep = sepmm * 1e-3;
   var plates = sep > 0 ? [-sep / 2, sep / 2] : [0], i, j, l, k;
   iLo = Math.max(0, iLo || 0);
   var a0 = Math.max(0, iLo - hr), ag = new Float64Array(nr), core = new Float64Array(nr), sides = new Float64Array(nr * nS);
   for (l = 0; l < this.lams.length; l++) {
      var s = o.pix / (this.lams[l] * o.F), norm = s * s / this.A / this.lams.length, cB = this.cB[l], sB = this.sB[l];
      for (i = a0; i < nr; i++) {
         var xi = this.rg[i] * s, amp = w * DS_sinc(w * xi), re = 0, im = 0;
         for (k = 0; k < plates.length; k++) { var ph = -2 * Math.PI * plates[k] * xi; re += amp * Math.cos(ph); im += amp * Math.sin(ph); }
         ag[i] = norm * (re * re + im * im);
      }
      for (i = iLo; i < nr; i++) {
         var acc = 0, p0 = Math.max(-hr, -i), p1 = Math.min(hr, nr - 1 - i);
         for (k = p0; k <= p1; k++) acc += kr[k + hr] * ag[i + k];
         core[i] += acc * cB;
         var o2 = i * nS;
         for (j = 0; j < nS; j++) sides[o2 + j] += acc * sB[j];
      }
   }
   var out = new Float64Array(nr), sc = new Float64Array(nS);
   for (i = 0; i < iLo; i++) out[i] = NaN;
   for (i = iLo; i < nr; i++) out[i] = core[i] - DS_median(sides, i * nS, nS, sc);
   return out;
};
// Linear interpolation of a profile on the unit-step grid starting at r0 (np.interp, ends held).
function DS_interpGrid(prof, r0, x) {
   var u = x - r0, n = prof.length;
   if (u <= 0) return prof[0];
   if (u >= n - 1) return prof[n - 1];
   var i = Math.floor(u), f = u - i;
   return prof[i] + (prof[i + 1] - prof[i]) * f;
}
// Fit of the vane width (and plate spacing) to the arm profiles (prototype fit1d): per star, the amplitude solves a weighted
// linear LS (weights 1/nz^2); residuals (d - A m) / sqrt(nz^2 + (0.05 A m)^2).  Grid w = 0.5 .. 4.0 mm step 0.1 (spacing
// 4 .. 30 mm step 0.5 for double vanes), cost sum min(r^2, 25); then the soft-L1 cost sum 2 f^2 (sqrt(1 + r^2/f^2) - 1),
// f = 2, is minimised by Nelder-Mead from the best grid point, within w 0.2 .. 8 mm, spacing 2 .. 40 mm.
// col: DS_inv1dCollect output; model: DS_Inv1dModel; opt: {double, sig, log, abort, sepRange: [mm, mm] (grid and bounds of the
// plate spacing instead of 4 .. 30 and 2 .. 40: the profiles barely tell a spacing from its double, see DS_findStars)}.
// Returns {w, sep (mm), cost (soft-L1), grid: {p, cost}, amps (per collected star, flux units), nEval}.
function DS_inv1dFit(col, model, opt) {
   var dbl = !!opt.double, log = opt.log || function () {}, rinMin = Infinity, k, i, nEval = 0;
   for (k = 0; k < col.stars.length; k++) rinMin = Math.min(rinMin, col.stars[k].rin);
   var r0 = model.rg[0], iLo = Math.max(0, Math.floor(rinMin - r0) - 1);
   function evalP(p, mode) {
      if (opt.abort && opt.abort()) throw new Error('aborted');
      nEval++;
      var prof = model.profile(p[0], dbl ? p[1] : 0, iLo), cost = 0, amps = [], ks, ka, ki;
      for (ks = 0; ks < col.stars.length; ks++) {
         var st = col.stars[ks], mvs = [], num = 0, den = 0;
         for (ka = 0; ka < st.arms.length; ka++) {
            var arm = st.arms[ka], mv = new Float64Array(arm.rho.length);
            for (ki = 0; ki < mv.length; ki++) {
               mv[ki] = DS_interpGrid(prof, r0, arm.rho[ki]);
               var wt = 1 / (arm.nz[ki] * arm.nz[ki]);
               num += wt * mv[ki] * arm.d[ki]; den += wt * mv[ki] * mv[ki];
            }
            mvs.push(mv);
         }
         var A = num / den; amps.push(A);
         for (ka = 0; ka < st.arms.length; ka++) {
            var ar = st.arms[ka], m2 = mvs[ka];
            for (ki = 0; ki < m2.length; ki++) {
               var e = 0.05 * A * m2[ki], r = (ar.d[ki] - A * m2[ki]) / Math.sqrt(ar.nz[ki] * ar.nz[ki] + e * e), r2 = r * r;
               cost += mode === 0 ? Math.min(r2, 25) : 8 * (Math.sqrt(1 + r2 / 4) - 1);
            }
         }
      }
      return { cost: cost, amps: amps };
   }
   // grid
   var sr = opt.sepRange || [4, 30], gb = null, gc = Infinity, w, sp, gw = DS_arange(0.5, 4.01, 0.1), gs = dbl ? DS_arange(sr[0], sr[1] + 0.1, 0.5) : [0];
   for (i = 0; i < gw.length; i++) for (k = 0; k < gs.length; k++) {
      w = gw[i]; sp = gs[k];
      var c = evalP([w, sp], 0).cost;
      if (c < gc) { gc = c; gb = [w, sp]; }
   }
   log('   grid best: vane width ' + gb[0].toFixed(2) + ' mm' + (dbl ? ', plate spacing ' + gb[1].toFixed(2) + ' mm' : '') + ' (' + nEval + ' models)');
   // Nelder-Mead on the soft-L1 cost, inside the bounds
   var n = dbl ? 2 : 1, lb = [0.2, opt.sepRange ? sr[0] : 2], ub = [8, opt.sepRange ? sr[1] : 40], step = [0.05, 0.25];
   function clampP(p) { var q = [], d; for (d = 0; d < n; d++) q.push(DS_clip(p[d], lb[d], ub[d])); if (!dbl) q.push(0); return q; }
   function fP(p) { return evalP(clampP(p), 1).cost; }
   var simp = [], fs = [], d;
   simp.push(clampP(gb)); fs.push(fP(simp[0]));
   for (d = 0; d < n; d++) { var v = DS_copy(simp[0]); v[d] += step[d]; v = clampP(v); simp.push(v); fs.push(fP(v)); }
   var it, cen;
   function along(t) { var q = [], e; for (e = 0; e < n; e++) q.push(cen[e] + t * (simp[n][e] - cen[e])); return clampP(q); }
   for (it = 0; it < 400; it++) {
      var ord = []; for (i = 0; i <= n; i++) ord.push(i);
      ord.sort(function (x, y) { return fs[x] - fs[y]; });
      var S2 = [], F2 = []; for (i = 0; i <= n; i++) { S2.push(simp[ord[i]]); F2.push(fs[ord[i]]); }
      simp = S2; fs = F2;
      var size = 0; for (i = 1; i <= n; i++) for (d = 0; d < n; d++) size = Math.max(size, Math.abs(simp[i][d] - simp[0][d]));
      if (fs[n] - fs[0] <= 1e-10 * Math.abs(fs[0]) + 1e-12 && size < 1e-5) break;
      if (size < 1e-7) break;
      cen = []; for (d = 0; d < n; d++) { var sm = 0; for (i = 0; i < n; i++) sm += simp[i][d]; cen.push(sm / n); }
      var xr = along(-1), fr = fP(xr);
      if (fr < fs[0]) { var xe = along(-2), fe = fP(xe); if (fe < fr) { simp[n] = xe; fs[n] = fe; } else { simp[n] = xr; fs[n] = fr; } }
      else if (fr < fs[n - 1]) { simp[n] = xr; fs[n] = fr; }
      else {
         var xc = fr < fs[n] ? along(-0.5) : along(0.5), fc = fP(xc);
         if (fc < Math.min(fr, fs[n])) { simp[n] = xc; fs[n] = fc; }
         else for (i = 1; i <= n; i++) {
            var q2 = []; for (d = 0; d < n; d++) q2.push(simp[0][d] + 0.5 * (simp[i][d] - simp[0][d]));
            simp[i] = clampP(q2); fs[i] = fP(simp[i]);
         }
      }
   }
   var bi = 0; for (i = 1; i <= n; i++) if (fs[i] < fs[bi]) bi = i;
   var pb = clampP(simp[bi]), fin = evalP(pb, 1), amps = [];
   for (k = 0; k < fin.amps.length; k++) amps.push(fin.amps[k] * opt.sig);
   log('   vane width ' + pb[0].toFixed(3) + ' mm' + (dbl ? ', plate spacing ' + pb[1].toFixed(3) + ' mm' : '') + ', soft-L1 cost ' + fin.cost.toFixed(1) +
       ' (' + nEval + ' models); star amplitudes ' + amps.map(function (v) { return v.toPrecision(4); }).join(' '));
   return { w: pb[0], sep: dbl ? pb[1] : 0, cost: fin.cost, grid: { p: gb, cost: gc }, amps: amps, nEval: nEval };
}
// Starting parameter vector of the joint fit from the 1-D inversion.  Amplitudes from the inversion (star matched by position
// within 5 px; otherwise the geometric mean of the inverted amplitudes), centres and angles at their nominal values, every
// vane width at the inverted width; with two half-widths per vane the second halves start at 0.8 x the width: the intensity
// is invariant under swapping the halves, so equal halves have a zero gradient toward asymmetry and would stay equal.
// Kernel = the stars' Moffat fwhm with beta >= 3; plate spacing from the inversion; angle clusters: second cluster 0.6 deg
// away with 20 % of the weight, spreads 0.05 deg.  Clipped to the bounds.
// L: DS_jointLayout; stars: joint stars [{x, y}]; col, inv: DS_inv1dCollect / DS_inv1dFit outputs; fw, be: star Moffat.
function DS_jointStartFromInv(L, stars, col, inv, fw, be, bounds) {
   var p = [], k, g, i, lg = 0, nf = 0;
   for (i = 0; i < L.n; i++) p.push(0);
   for (k = 0; k < inv.amps.length; k++) if (inv.amps[k] > 0) { lg += Math.log(inv.amps[k]); nf++; }
   lg = nf > 0 ? lg / nf : 0;
   for (k = 0; k < L.K; k++) {
      var best = -1, bd = 25;
      for (i = 0; i < col.stars.length; i++) {
         var dx = col.stars[i].cx - stars[k].x, dy = col.stars[i].cy - stars[k].y, d2 = dx * dx + dy * dy;
         if (d2 < bd && inv.amps[i] > 0) { bd = d2; best = i; }
      }
      p[L.lga + k] = best >= 0 ? Math.log(inv.amps[best]) : lg;
   }
   for (g = 0; g < L.G; g++) { p[L.wg + g] = inv.w; if (L.two) p[L.wg2 + g] = 0.8 * inv.w; }
   p[L.ker] = fw; p[L.ker + 1] = Math.max(be, 3);
   if (L.fsep) p[L.sep] = inv.sep;
   if (L.clusters) for (g = 0; g < L.G; g++) { p[L.cl + g] = 0.6; p[L.cl + L.G + g] = 0.2; p[L.cl + 2 * L.G + g] = 0.05; p[L.cl + 3 * L.G + g] = 0.05; }
   if (bounds) for (i = 0; i < L.n; i++) p[i] = DS_clip(p[i], bounds.lb[i], bounds.ub[i]);
   return p;
}

// ---------------------------------------------------------------------------
// Data-driven correction per arm (prototype correct2d.py, run in the chain with the joint halo as the background).
// The joint fit gives one physical spike per direction, the same for both arms.  Real arms differ: one vane half
// carries cables, the spider flexes, the master mixes subs.  Per star and per ARM (each half of each direction):
//   m_arm(rho, t) = exp(c(rho)) * sum_comp wt T_comp(rho, (t - delta(rho)) exp(-s(rho)))
// c = log gain, delta = lateral offset (px), s = log width: piecewise linear in log(rho) on nodes 30 % apart, from r0
// (where the corridor is narrow compared with the radius) to rend (where the physical spike falls below sigmin sigma
// on its axis), faded to zero over one node spacing beyond.
// Data: medians of (master - joint halo - other stars) in cells of the arm's corridor (rho bins of max(4 px, 4 %),
// 1-px t bins).  Nuisance unknowns per rho bin: a background offset and a slope across the corridor (a flat or tilted
// error of the halo must not pass for spike), prior sd 0.3 sigma + bgf times the halo level.  Prior on the fields:
// zero mean, sd tau, second-difference smoothness.  Cell noise: median of n pixels (1.2533^2 sigma^2 (1 + S/B) / n),
// Cauchy weights (scale cs), 6 Gauss-Newton steps (the arms of a star updated together from the previous state),
// steps capped at 0.5 per field; posterior sd from the inverse normal matrix times max(1, chi^2 / cell).
// ---------------------------------------------------------------------------
function DS_corridorT(r, fw) { return Math.min(56, 3 * fw + 0.035 * r); }
// Inner 20-px ramp from rin and outer 60-px taper to R of a star's removed spike model (prototype sub2d.py).
function DS_starRamp(r, rin, R) { return DS_clip((r - rin) / 20, 0, 1) * DS_clip((R - r) / 60, 0, 1); }
function DS_starBox(s, W, H) {
   return { x0: Math.floor(Math.max(0, s.cx - s.R)), x1: Math.floor(Math.min(W, s.cx + s.R + 1)),
            y0: Math.floor(Math.max(0, s.cy - s.R)), y1: Math.floor(Math.min(H, s.cy + s.R + 1)) };
}
// Physical spike model of a star with its ramp at pixels xs, ys -> out.
function DS_starModelAt(comps, s, xs, ys, out) {
   DS_spikesAt(comps, s.amp, s.cx, s.cy, xs, ys, out);
   for (var i = 0; i < xs.length; i++) {
      var dx = xs[i] - s.cx, dy = ys[i] - s.cy;
      out[i] *= DS_starRamp(Math.sqrt(dx * dx + dy * dy), s.rin, s.R);
   }
}
// Geometry of the arms of one star: arms ordered (direction 0, +), (0, -), (1, +), ...; nodes of the fields.
function DS_armGeo(comps, nodes) {
   var o = { arms: [], cc: [], cs: [], nodes: nodes, nN: nodes.length, ln: [], f: new Float64Array(3) }, g, c, i;
   for (i = 0; i < nodes.length; i++) o.ln.push(Math.log(nodes[i]));
   o.lnEnd = Math.log(nodes[nodes.length - 1] * 1.3); o.l13 = Math.log(1.3);
   for (g = 0; g < comps.length; g++) {
      var u = comps[g][0].ang * Math.PI / 180, cc = [], cs = [];
      o.arms.push({ g: g, sg: 1, cu: Math.cos(u), su: Math.sin(u) });
      o.arms.push({ g: g, sg: -1, cu: Math.cos(u), su: Math.sin(u) });
      for (c = 0; c < comps[g].length; c++) { var v = comps[g][c].ang * Math.PI / 180; cc.push(Math.cos(v)); cs.push(Math.sin(v)); }
      o.cc.push(cc); o.cs.push(cs);
   }
   return o;
}
// Hat interval and weights of the fields at radius rho along the arm -> f = [j, wr, fade].
function DS_armFields(geo, rho, f) {
   var nN = geo.nN, ln = geo.ln, lr = Math.log(DS_clip(rho, geo.nodes[0], geo.nodes[nN - 1]));
   var j = DS_searchLeft(ln, lr) - 1;
   if (j < 0) j = 0;
   if (j > nN - 2) j = nN - 2;
   f[0] = j; f[1] = (lr - ln[j]) / (ln[j + 1] - ln[j]);
   f[2] = DS_clip((geo.lnEnd - Math.log(Math.max(rho, 1))) / geo.l13, 0, 1);
}
// Corrected (unramped) model of arm ai at offset dx, dy from the star centre; x = [c(nN), delta(nN), s(nN)].
// With der (Float64Array(6)): der = [m, dm/ddelta, dm/ds, j, wr, fade] (dm/dc = m); zero outside the arm's half-plane.
function DS_armEval(geo, comps, amp, ai, x, dx, dy, der) {
   var a = geo.arms[ai], sg = a.sg, rhoA = sg * (dx * a.cu + dy * a.su);
   if (!(rhoA > 0)) { if (der) { der[0] = 0; der[1] = 0; der[2] = 0; der[3] = 0; der[4] = 0; der[5] = 0; } return 0; }
   var f = geo.f, nN = geo.nN;
   DS_armFields(geo, rhoA, f);
   var j = f[0], wr = f[1], fade = f[2];
   var cf = ((1 - wr) * x[j] + wr * x[j + 1]) * fade, df = ((1 - wr) * x[nN + j] + wr * x[nN + j + 1]) * fade;
   var sf = ((1 - wr) * x[2 * nN + j] + wr * x[2 * nN + j + 1]) * fade, es = Math.exp(-sf);
   var lst = comps[a.g], cc = geo.cc[a.g], cs = geo.cs[a.g], m0 = 0, dT = 0, tdT = 0, c;
   for (c = 0; c < lst.length; c++) {
      var T = lst[c].T, wt = lst[c].wt;
      var rho = sg * (dx * cc[c] + dy * cs[c]), t = sg * (-dx * cs[c] + dy * cc[c]), tp = (t - df) * es;
      m0 += wt * DS_lookup(T, rho, tp);
      if (der) { var d = wt * (DS_lookup(T, rho, tp + 0.5) - DS_lookup(T, rho, tp - 0.5)); dT += d; tdT += d * tp; }
   }
   var e = amp * Math.exp(cf), m = e * m0;
   if (der) { der[0] = m; der[1] = -dT * e * es; der[2] = -tdT * e; der[3] = j; der[4] = wr; der[5] = fade; }
   return m;
}
// Fields prior (I + D2' D2 / 0.25) / tau^2, added to N (ncol x ncol) at offset off.
function DS_armPriorAdd(N, ncol, off, nN, tau) {
   var P = new Float64Array(nN * nN), i, a, b, s = 1 / (tau * tau), c3 = [1, -2, 1];
   for (i = 0; i < nN; i++) P[i * nN + i] = 1;
   for (i = 0; i < nN - 2; i++) for (a = 0; a < 3; a++) for (b = 0; b < 3; b++) P[(i + a) * nN + i + b] += c3[a] * c3[b] / 0.25;
   for (a = 0; a < nN; a++) for (b = 0; b < nN; b++) N[(off + a) * ncol + off + b] += P[a * nN + b] * s;
   return P;
}
// Correction of star k.  img = {data, w, h, x0, y0} (master or a window holding the star's box), stars[j] = {cx, cy,
// amp, R, rin}, comps = DS_SpikeTables.components(...) (angle mixtures included).
// opt: {W, H (master size), sig, bg0 (sky), fw, halo (joint halo of star k, DS_haloEval), tau {c, d, s} (0.25, 1, 0.15),
//       sigmin (2), cs (3), bgf (0.01), iters (6), log, wantCells}
// Returns {k, skipped, nodes, r0, rend, arms: [{g, sg, angle, c[], d[], s[], ec[], ed[], es[]}], cost[]}.
function DS_armCorrect(img, stars, k, comps, opt) {
   var s = stars[k], fw = opt.fw, sig = opt.sig, bg0 = opt.bg0, log = opt.log || function () {};
   var tau = opt.tau || { c: 0.25, d: 1.0, s: 0.15 }, sigmin = opt.sigmin === undefined ? 2.0 : opt.sigmin;
   var CS = opt.cs || 3.0, bgf = opt.bgf === undefined ? 0.01 : opt.bgf, ITER = opt.iters || 6;
   var cx = s.cx, cy = s.cy, R = s.R, rin = s.rin, G = comps.length, NA = 2 * G, i, ai, g, c, q;
   var res = { k: k, skipped: true, nodes: null, arms: [], cost: [] };
   // where the physical spike drops below sigmin sigma on its axis (the largest over the directions)
   var rs = DS_arange(rin, R, 2.0), rend = rin;
   for (g = 0; g < G; g++) {
      var best = -Infinity;
      for (i = 0; i < rs.length; i++) {
         var v = 0;
         for (c = 0; c < comps[g].length; c++) v += comps[g][c].wt * DS_lookup(comps[g][c].T, rs[i], 0);
         if (v * s.amp >= sigmin * sig && rs[i] > best) best = rs[i];
      }
      if (best > rend) rend = best;
   }
   var r0 = rin;
   while (r0 < 2.2 * DS_corridorT(r0, fw)) r0 += 1.0;
   res.r0 = r0; res.rend = rend;
   if (rend < r0 * 1.6) { log('   star ' + k + ': spike too faint beyond ' + r0.toFixed(0) + ' px for a correction'); return res; }
   var nodes = [r0];
   while (nodes[nodes.length - 1] * 1.3 < rend) nodes.push(nodes[nodes.length - 1] * 1.3);
   nodes.push(rend);
   var geo = DS_armGeo(comps, nodes), nN = nodes.length, NF = 3 * nN;
   res.nodes = nodes; res.skipped = false;
   // corridor pixels of each arm (nearest arm by |t| among the arms ahead of the pixel), r0 <= rho <= 1.3 rend
   var box = DS_starBox(s, opt.W, opt.H), A = img.data, iw = img.w;
   if (box.x0 < img.x0 || box.y0 < img.y0 || box.x1 > img.x0 + img.w || box.y1 > img.y0 + img.h) throw new Error('DS_armCorrect: image does not hold the box of star ' + k);
   var redgs = [], rlim = rend * 1.3;
   var P = [];
   for (ai = 0; ai < NA; ai++) {
      var re = [nodes[0]];
      while (re[re.length - 1] < rlim) { var l = re[re.length - 1]; re.push(l + Math.max(4.0, 0.04 * l)); }
      redgs.push(re);
      P.push({ dx: [], dy: [], rho: [], t: [], bg: [], dat: [], x: [], y: [] });
   }
   var hidx = new Int32Array(64), hval = new Float64Array(64), h = opt.halo;
   var rhoA = new Float64Array(NA), tA = new Float64Array(NA), x, y;
   for (y = box.y0; y < box.y1; y++) for (x = box.x0; x < box.x1; x++) {
      var dx = x - cx, dy = y - cy, am = -1, tmin = Infinity;
      for (ai = 0; ai < NA; ai++) {
         var ar = geo.arms[ai];
         rhoA[ai] = ar.sg * (dx * ar.cu + dy * ar.su); tA[ai] = ar.sg * (-dx * ar.su + dy * ar.cu);
         if (rhoA[ai] > 0 && Math.abs(tA[ai]) < tmin) { tmin = Math.abs(tA[ai]); am = ai; }
      }
      if (am < 0) continue;
      var ro = rhoA[am];
      if (ro < rin || ro > R || tmin > DS_corridorT(ro, fw)) continue;
      if (ro > rlim || ro < nodes[0]) continue;
      var nk = DS_haloRow(h.nodes, h.Q, h.MMAX, h.cx, h.cy, x, y, hidx, hval), bgv = 0;
      for (q = 0; q < nk; q++) bgv += h.beta[hidx[q]] * hval[q];
      var pp = P[am];
      pp.dx.push(dx); pp.dy.push(dy); pp.rho.push(ro); pp.t.push(tA[am]); pp.bg.push(bgv); pp.x.push(x); pp.y.push(y);
      pp.dat.push(A[(y - img.y0) * iw + (x - img.x0)] - bgv);
   }
   // other stars (their physical model with the ramp) under the corridors
   for (ai = 0; ai < NA; ai++) {
      var pa = P[ai], np = pa.x.length, oth = new Float64Array(np), tmp = new Float64Array(np), j2;
      for (j2 = 0; j2 < stars.length; j2++) {
         if (j2 === k) continue;
         var bj = DS_starBox(stars[j2], opt.W, opt.H);
         if (bj.x1 <= box.x0 || bj.x0 >= box.x1 || bj.y1 <= box.y0 || bj.y0 >= box.y1) continue;
         DS_starModelAt(comps, stars[j2], pa.x, pa.y, tmp);
         for (i = 0; i < np; i++) oth[i] += tmp[i];
      }
      for (i = 0; i < np; i++) pa.dat[i] -= oth[i];
   }
   // cells: rho bin rb (edges redg), t bin floor(t + T(redg[rb])), in increasing id order
   var C = [], NT = 129;
   for (ai = 0; ai < NA; ai++) {
      var pz = P[ai], n = pz.x.length, re2 = redgs[ai], nrb = re2.length - 1, cid = new Int32Array(n);
      for (i = 0; i < n; i++) {
         var rb = DS_clip(DS_searchLeft(re2, pz.rho[i]) - 1, 0, re2.length - 2), Tb = DS_corridorT(re2[rb], fw);
         var tb = DS_clip(Math.floor(pz.t[i] + Tb), 0, NT - 1);
         cid[i] = rb * NT + tb;
      }
      var ncell = nrb * NT, counts = new Int32Array(ncell + 1);
      for (i = 0; i < n; i++) counts[cid[i] + 1]++;
      for (q = 0; q < ncell; q++) counts[q + 1] += counts[q];
      var pos = new Int32Array(counts), ord = new Int32Array(n);
      for (i = 0; i < n; i++) ord[pos[cid[i]]++] = i;
      var cnt = [], med = [], halo = [], tc = [], rc = [], rbc = [], inv = new Int32Array(n);
      var scratch = new Float64Array(Math.max(1, n)), vals = new Float64Array(Math.max(1, n));
      for (q = 0; q < ncell; q++) {
         var m = counts[q + 1] - counts[q];
         if (m <= 0) continue;
         var ci = cnt.length, u;
         for (u = 0; u < m; u++) { var pi = ord[counts[q] + u]; inv[pi] = ci; vals[u] = pz.dat[pi]; }
         cnt.push(m); med.push(DS_median(vals, 0, m, scratch)); rbc.push((q / NT) | 0);
         halo.push(0); tc.push(0); rc.push(0);
      }
      // cell means summed in pixel order (as numpy's bincount)
      var nc = cnt.length, hs = new Float64Array(nc), ts = new Float64Array(nc), rsum = new Float64Array(nc);
      for (i = 0; i < n; i++) { var cc2 = inv[i]; hs[cc2] += pz.bg[i] - bg0; ts[cc2] += pz.t[i]; rsum[cc2] += pz.rho[i]; }
      for (q = 0; q < nc; q++) { halo[q] = hs[q] / cnt[q]; tc[q] = ts[q] / cnt[q]; rc[q] = rsum[q] / cnt[q]; }
      var Tc = [];
      for (q = 0; q < nc; q++) Tc.push(DS_corridorT(re2[rbc[q]], fw));
      C.push({ n: n, inv: inv, nc: nc, cnt: cnt, med: med, halo: halo, t: tc, r: rc, rb: rbc, nrb: nrb, Tc: Tc, b: new Float64Array(2 * nrb), err: null });
   }
   if (opt.wantCells) res.cells = C;
   // Gauss-Newton
   var xs = [], der = new Float64Array(6);
   for (ai = 0; ai < NA; ai++) xs.push(new Float64Array(NF));
   var taus = [tau.c, tau.d, tau.s];
   for (var it = 0; it < ITER; it++) {
      var others = [];
      for (ai = 0; ai < NA; ai++) {
         var pb = P[ai], o2 = new Float64Array(pb.x.length), aj;
         for (aj = 0; aj < NA; aj++) {
            if (aj === ai) continue;
            for (i = 0; i < o2.length; i++) o2[i] += DS_armEval(geo, comps, s.amp, aj, xs[aj], pb.dx[i], pb.dy[i], null);
         }
         others.push(o2);
      }
      var cost = 0, newx = [];
      for (ai = 0; ai < NA; ai++) {
         var Cc = C[ai], ncl = Cc.nc, pc = P[ai];
         newx.push(xs[ai]);
         if (ncl < 30) continue;
         var nrb2 = Cc.nrb, ncol = NF + 2 * nrb2, mc = new Float64Array(ncl), oc = new Float64Array(ncl), Jf = new Float64Array(ncl * NF);
         for (i = 0; i < pc.x.length; i++) {
            var ce = Cc.inv[i], ic = 1 / Cc.cnt[ce];
            DS_armEval(geo, comps, s.amp, ai, xs[ai], pc.dx[i], pc.dy[i], der);
            mc[ce] += der[0] * ic; oc[ce] += others[ai][i] * ic;
            var jj = der[3], w0 = (1 - der[4]) * der[5] * ic, w1 = der[4] * der[5] * ic, o3 = ce * NF;
            Jf[o3 + jj] += der[0] * w0; Jf[o3 + jj + 1] += der[0] * w1;
            Jf[o3 + nN + jj] += der[1] * w0; Jf[o3 + nN + jj + 1] += der[1] * w1;
            Jf[o3 + 2 * nN + jj] += der[2] * w0; Jf[o3 + 2 * nN + jj + 1] += der[2] * w1;
         }
         var N = new Float64Array(ncol * ncol), rhs = new Float64Array(ncol), xfull = new Float64Array(ncol), b, cI;
         for (q = 0; q < NF; q++) xfull[q] = xs[ai][q];
         for (q = 0; q < 2 * nrb2; q++) xfull[NF + q] = Cc.b[q];
         var chi2 = 0;
         for (cI = 0; cI < ncl; cI++) {
            var varp = sig * sig * (1 + Math.max(Cc.halo[cI] + mc[cI] + oc[cI], 0) / bg0), vv = 1.2533 * 1.2533 * varp / Cc.cnt[cI];
            var rbI = Cc.rb[cI], tt = Cc.t[cI] / Cc.Tc[cI];
            var r = Cc.med[cI] - oc[cI] - mc[cI] - Cc.b[rbI] - Cc.b[nrb2 + rbI] * tt;
            var z = r / Math.sqrt(vv), zz = (z / CS) * (z / CS), w = 1 / (1 + zz) / vv;
            cost += Math.log(1 + zz); chi2 += w * r * r;
            var o4 = cI * NF, a1, b1, i0 = NF + rbI, i1 = NF + nrb2 + rbI;
            for (a1 = 0; a1 < NF; a1++) {
               var ja = Jf[o4 + a1];
               if (ja === 0) continue;
               var wja = w * ja;
               rhs[a1] += wja * r;
               for (b1 = 0; b1 < NF; b1++) if (Jf[o4 + b1] !== 0) N[a1 * ncol + b1] += wja * Jf[o4 + b1];
               N[a1 * ncol + i0] += wja; N[i0 * ncol + a1] += wja;
               N[a1 * ncol + i1] += wja * tt; N[i1 * ncol + a1] += wja * tt;
            }
            N[i0 * ncol + i0] += w; N[i0 * ncol + i1] += w * tt; N[i1 * ncol + i0] += w * tt; N[i1 * ncol + i1] += w * tt * tt;
            rhs[i0] += w * r; rhs[i1] += w * r * tt;
         }
         // prior
         var Pf = [];
         for (q = 0; q < 3; q++) Pf.push(DS_armPriorAdd(N, ncol, q * nN, nN, taus[q]));
         var hb = new Float64Array(nrb2), hn = new Float64Array(nrb2);
         for (cI = 0; cI < ncl; cI++) { hb[Cc.rb[cI]] += Cc.halo[cI]; hn[Cc.rb[cI]] += 1; }
         for (b = 0; b < nrb2; b++) {
            var tb0 = 0.3 * sig + bgf * Math.max(hb[b] / Math.max(hn[b], 1), 0), pr = 1 / (tb0 * tb0);
            N[(NF + b) * ncol + NF + b] += pr; N[(NF + nrb2 + b) * ncol + NF + nrb2 + b] += pr;
            rhs[NF + b] -= pr * xfull[NF + b]; rhs[NF + nrb2 + b] -= pr * xfull[NF + nrb2 + b];
         }
         for (q = 0; q < 3; q++) {
            var sc = 1 / (taus[q] * taus[q]), a2, b2;
            for (a2 = 0; a2 < nN; a2++) { var sp = 0; for (b2 = 0; b2 < nN; b2++) sp += Pf[q][a2 * nN + b2] * xfull[q * nN + b2]; rhs[q * nN + a2] -= sp * sc; }
         }
         var Lc = DS_cholesky(N, ncol), step = DS_cholSolve(Lc, ncol, rhs), mx = 0;
         for (q = 0; q < NF; q++) mx = Math.max(mx, Math.abs(step[q]));
         var damp = Math.min(1.0, 0.5 / Math.max(mx, 1e-12)), nx = new Float64Array(NF);
         for (q = 0; q < NF; q++) nx[q] = xfull[q] + step[q] * damp;
         for (q = 0; q < 2 * nrb2; q++) Cc.b[q] = xfull[NF + q] + step[NF + q] * damp;
         newx[ai] = nx;
         if (it === ITER - 1) {
            var chi = Math.max(1, chi2 / ncl), err = new Float64Array(NF), e1 = new Float64Array(ncol);
            for (q = 0; q < NF; q++) {
               e1[q] = 1; var col = DS_cholSolve(Lc, ncol, e1); e1[q] = 0;
               err[q] = Math.sqrt(Math.max(col[q], 0) * chi);
            }
            Cc.err = err;
         }
      }
      xs = newx; res.cost.push(cost);
      log('   star ' + k + ' iteration ' + it + ': robust cost ' + cost.toPrecision(4));
   }
   for (ai = 0; ai < NA; ai++) {
      var xa = xs[ai], ea = C[ai].err || new Float64Array(NF), ga = geo.arms[ai], o5 = { g: ga.g, sg: ga.sg, angle: (comps[ga.g][0].ang + (ga.sg > 0 ? 0 : 180)) % 360, c: [], d: [], s: [], ec: [], ed: [], es: [] };
      for (q = 0; q < nN; q++) {
         o5.c.push(xa[q]); o5.d.push(xa[nN + q]); o5.s.push(xa[2 * nN + q]);
         o5.ec.push(ea[q]); o5.ed.push(ea[nN + q]); o5.es.push(ea[2 * nN + q]);
      }
      res.arms.push(o5);
   }
   return res;
}
// Removed spike model of a star (ramped): with its correction per arm when one was fitted, else the physical model.
// zero = true evaluates the same arms without the correction (the physical model split in arms, for comparisons).
function DS_starCorrModelAt(comps, s, corr, xs, ys, out, zero) {
   if (!corr || corr.skipped) { DS_starModelAt(comps, s, xs, ys, out); return; }
   var geo = DS_armGeo(comps, corr.nodes), nN = geo.nN, NA = geo.arms.length, X = [], ai, i, q;
   for (ai = 0; ai < NA; ai++) {
      var xa = new Float64Array(3 * nN), a = corr.arms[ai];
      if (!zero) for (q = 0; q < nN; q++) { xa[q] = a.c[q]; xa[nN + q] = a.d[q]; xa[2 * nN + q] = a.s[q]; }
      X.push(xa);
   }
   for (i = 0; i < xs.length; i++) {
      var dx = xs[i] - s.cx, dy = ys[i] - s.cy, v = 0;
      for (ai = 0; ai < NA; ai++) v += DS_armEval(geo, comps, s.amp, ai, X[ai], dx, dy, null);
      out[i] = v * DS_starRamp(Math.sqrt(dx * dx + dy * dy), s.rin, s.R);
   }
}

// ---------------------------------------------------------------------------
// Star finding (prototype bright.py, seeing.py; spike directions and extent are new: the prototype was given them).
// The master is a Float32Array A (W x H, row-major, values as in the image, [0, 1] for PixInsight).
// ---------------------------------------------------------------------------
// Rounding to float32 through a typed array (the ES2015 rounding call may be missing from the PJSR engine).
var DS_F32 = new Float32Array(1);
function DS_f32(v) { DS_F32[0] = v; return DS_F32[0]; }
// Median of float32 values as numpy computes it on a float32 array (the mean of the two middle values in float32).
function DS_medianF32(v) {
   var n = v.length, s = new Float64Array(n), m = n >> 1, i;
   for (i = 0; i < n; i++) s[i] = v[i];
   var hi = DS_select(s, n, m);
   if (n & 1) return hi;
   var lo = -Infinity;
   for (i = 0; i < m; i++) if (s[i] > lo) lo = s[i];
   return DS_f32(DS_f32(lo + hi) / 2);
}
// Sky level and noise: median and 1.4826 MAD of every 7th pixel of every 7th row (in float32 throughout, as numpy does
// on the prototype's float32 master).
function DS_skyStats(A, W, H) {
   var nx = Math.ceil(W / 7), ny = Math.ceil(H / 7), s = new Float32Array(nx * ny), x, y, k = 0, i;
   for (y = 0; y < H; y += 7) for (x = 0; x < W; x += 7) s[k++] = A[y * W + x];
   var bg = DS_medianF32(s);
   for (i = 0; i < s.length; i++) s[i] = Math.abs(DS_f32(s[i] - bg));
   return { bg: bg, sig: DS_f32(DS_f32(1.4826) * DS_medianF32(s)), max: (function () { var m = -Infinity; for (var j = 0; j < A.length; j++) if (A[j] > m) m = A[j]; return m; })() };
}
// Reflect ('d c b a | a b c d | d c b a') index into [0, n).
function DS_reflectIdx(i, n) {
   while (i < 0 || i >= n) { if (i < 0) i = -i - 1; if (i >= n) i = 2 * n - i - 1; }
   return i;
}
// Box mean of odd size (scipy.ndimage.uniform_filter, mode 'reflect', on float32: first along y, rounded to float32,
// then along x, rounded to float32; the same running sums, so the values are bit-identical), streamed row by row.
// onRow(y, row) receives each filtered row (a Float32Array reused between calls).
function DS_boxFilterRows(A, W, H, size, onRow) {
   var s1 = size >> 1, s2 = size - s1 - 1, col = new Float64Array(W), r1 = new Float32Array(W), out = new Float32Array(W);
   var ext = new Float64Array(W + size), x, y, j;
   for (x = 0; x < W; x++) {
      var t = 0;
      for (j = -s1; j <= s2; j++) t += A[DS_reflectIdx(j, H) * W + x];
      col[x] = t / size;
   }
   for (y = 0; y < H; y++) {
      if (y > 0) {
         var ya = DS_reflectIdx(y + s2, H) * W, yb = DS_reflectIdx(y - s1 - 1, H) * W;
         for (x = 0; x < W; x++) col[x] += (A[ya + x] - A[yb + x]) / size;
      }
      for (x = 0; x < W; x++) r1[x] = col[x];
      for (j = 0; j < W + size - 1; j++) ext[j] = r1[DS_reflectIdx(j - s1, W)];
      var tt = 0;
      for (j = 0; j < size; j++) tt += ext[j];
      tt /= size; out[0] = tt;
      for (x = 1; x < W; x++) { tt += (ext[x + size - 1] - ext[x - 1]) / size; out[x] = tt; }
      onRow(y, out);
   }
}
// Local maxima of the box-filtered image above lo (and below hi): pixels equal to the maximum of their (2 half + 1)^2
// window (scipy maximum_filter, mode 'reflect' = window clipped to the image).  Only pixels above lo can win, so the
// test runs on those, on a grid of cells.  Returns [{x, y, v}] sorted by decreasing v, ties in raster order.
function DS_localMaxima(A, W, H, size, half, lo, hi) {
   var cx = [], cy = [], cv = [];
   DS_boxFilterRows(A, W, H, size, function (y, row) {
      for (var x = 0; x < W; x++) if (row[x] > lo) { cx.push(x); cy.push(y); cv.push(row[x]); }
   });
   var n = cx.length, ord = [], i, k;
   for (i = 0; i < n; i++) ord.push(i);
   ord.sort(function (a, b) { return cv[b] - cv[a] || a - b; });
   var cs = half + 1, gw = Math.ceil(W / cs), gh = Math.ceil(H / cs), cells = {}, out = [];
   for (k = 0; k < n; k++) {
      var p = ord[k], px = cx[p], py = cy[p], v = cv[p], gx = Math.floor(px / cs), gy = Math.floor(py / cs), peak = true, a, b;
      for (b = gy - 1; b <= gy + 1 && peak; b++) for (a = gx - 1; a <= gx + 1 && peak; a++) {
         if (a < 0 || b < 0 || a >= gw || b >= gh) continue;
         var L = cells[b * gw + a];
         if (!L) continue;
         for (i = 0; i < L.length; i++) {
            var q = L[i];
            if (cv[q] <= v) break;                          // cells list in decreasing value: no larger one left
            if (Math.abs(cx[q] - px) <= half && Math.abs(cy[q] - py) <= half) { peak = false; break; }
         }
      }
      var key = gy * gw + gx;
      (cells[key] || (cells[key] = [])).push(p);
      if (peak && (hi === undefined || v < hi)) out.push({ x: px, y: py, v: v });
   }
   return out;
}
// The brightest stars (prototype bright.py): peaks of the 5x5 mean that are the maximum of their 101 x 101 window and
// above sky + 2000 sigma, the brightest first, at least 150 px apart; flux proxy = sum of (A - sky) on 81 x 81 px.
function DS_brightStars(A, W, H, bg, sig, nmax) {
   var pk = DS_localMaxima(A, W, H, 5, 50, bg + 2000 * sig), out = [], i, j;
   for (i = 0; i < pk.length && out.length < (nmax || 12); i++) {
      var x = pk[i].x, y = pk[i].y, near = false;
      for (j = 0; j < out.length; j++) if ((x - out[j].x) * (x - out[j].x) + (y - out[j].y) * (y - out[j].y) < 150 * 150) { near = true; break; }
      if (near) continue;
      var f = 0, xx, yy;
      for (yy = Math.max(0, y - 40); yy < Math.min(H, y + 41); yy++) for (xx = Math.max(0, x - 40); xx < Math.min(W, x + 41); xx++) f += A[yy * W + xx] - bg;
      out.push({ x: x, y: y, peak: pk[i].v, flux: f });
   }
   return { stars: out, peaks: pk };
}
// Robust Moffat fit (soft-L1 loss of scale fs, bounds) on a (2 half + 1)^2 box at integer (x, y):
//   A (1 + ((X - x0)^2 + (Y - y0)^2) / al^2)^-be + b.   Levenberg-Marquardt on the reweighted problem.
// Returns {p: [A, x0, y0, al, be, b], fwhm, rms (relative to A)} or null.
function DS_moffatFit(A, W, H, x, y, half, bg, fs) {
   var n = 2 * half + 1, N = n * n, c = new Float64Array(N), X = new Float64Array(N), Y = new Float64Array(N), i, j, k = 0, mx = -Infinity;
   for (j = -half; j <= half; j++) for (i = -half; i <= half; i++) { c[k] = A[(y + j) * W + x + i]; X[k] = i; Y[k] = j; if (c[k] > mx) mx = c[k]; k++; }
   var lb = [0, -3, -3, 0.5, 1.2, -1], ub = [10, 3, 3, 30, 12, 1], p = [mx - bg, 0, 0, 3, 3, bg];
   for (i = 0; i < 6; i++) p[i] = DS_clip(p[i], lb[i], ub[i]);
   var r = new Float64Array(N), J = new Float64Array(N * 6);
   function resid(q, wantJ) {
      var cost = 0;
      for (var m = 0; m < N; m++) {
         var dx = X[m] - q[1], dy = Y[m] - q[2], al2 = q[3] * q[3], u = 1 + (dx * dx + dy * dy) / al2, lu = Math.log(u), f = Math.exp(-q[4] * lu);
         r[m] = q[0] * f + q[5] - c[m];
         var z = r[m] * r[m] / (fs * fs); cost += 2 * (Math.sqrt(1 + z) - 1);
         if (wantJ) {
            var g = -q[0] * q[4] * f / u;                  // d model / d u
            J[m * 6] = f; J[m * 6 + 1] = g * (-2 * dx / al2); J[m * 6 + 2] = g * (-2 * dy / al2);
            J[m * 6 + 3] = g * (-2 * (dx * dx + dy * dy) / (al2 * q[3])); J[m * 6 + 4] = -q[0] * f * lu; J[m * 6 + 5] = 1;
         }
      }
      return cost;
   }
   var cost = resid(p, true), lam = 1e-3, it;
   for (it = 0; it < 100; it++) {
      var Nm = new Float64Array(36), g6 = new Float64Array(6), a, b, m;
      for (m = 0; m < N; m++) {
         var z2 = r[m] * r[m] / (fs * fs), w = 1 / Math.sqrt(1 + z2);
         for (a = 0; a < 6; a++) { var wa = w * J[m * 6 + a]; g6[a] -= wa * r[m]; for (b = 0; b <= a; b++) Nm[a * 6 + b] += wa * J[m * 6 + b]; }
      }
      for (a = 0; a < 6; a++) for (b = 0; b < a; b++) Nm[b * 6 + a] = Nm[a * 6 + b];
      var improved = false;
      for (var tr = 0; tr < 12; tr++) {
         var M2 = new Float64Array(Nm);
         for (a = 0; a < 6; a++) M2[a * 6 + a] = Nm[a * 6 + a] * (1 + lam) + 1e-30;
         var st;
         try { st = DS_solveSPD(M2, 6, g6); } catch (e) { lam *= 10; continue; }
         var q = [];
         for (a = 0; a < 6; a++) q.push(DS_clip(p[a] + st[a], lb[a], ub[a]));
         var cq = resid(q, false);
         if (cq < cost) {
            var dc = cost - cq; p = q; cost = resid(p, true); lam = Math.max(lam / 3, 1e-9); improved = true;
            if (dc < 1e-10 * cost) it = 1000;
            break;
         }
         lam *= 10;
      }
      if (!improved) break;
   }
   resid(p, false);
   var ss = 0;
   for (m = 0; m < N; m++) ss += r[m] * r[m];
   return { p: p, fwhm: 2 * p[3] * Math.sqrt(Math.pow(2, 1 / p[4]) - 1), beta: p[4], rms: Math.sqrt(ss / N) / p[0] };
}
// Seeing (prototype seeing.py): Moffat fits on up to nmax stars that are peaks of the 3x3 mean in a 41 x 41 window,
// above sky + 300 sigma and below 30 % of the way to the maximum (unsaturated), drawn in a seeded random order; fits with
// rms below 3 % of the amplitude kept; median FWHM and beta.
function DS_seeing(A, W, H, bg, sig, mx, opt) {
   opt = opt || {};
   var nmax = opt.nmax || 40, half = 15, pk = DS_localMaxima(A, W, H, 3, 20, bg + 300 * sig, bg + 0.3 * (mx - bg)), i;
   var rnd = DS_rng(opt.seed || 1);
   for (i = pk.length - 1; i > 0; i--) { var j = Math.floor(rnd() * (i + 1)), t = pk[i]; pk[i] = pk[j]; pk[j] = t; }
   var fw = [], be = [];
   for (i = 0; i < pk.length && fw.length < nmax; i++) {
      var x = pk[i].x, y = pk[i].y;
      if (y < half || x < half || y >= H - half || x >= W - half) continue;
      var f = DS_moffatFit(A, W, H, x, y, half, bg, 5 * sig);
      if (f && f.rms < 0.03) { fw.push(f.fwhm); be.push(f.beta); }
   }
   return { fwhm: fw.length ? DS_arrMedian(fw) : NaN, beta: be.length ? DS_arrMedian(be) : NaN, n: fw.length, candidates: pk.length };
}
// Spike directions (new): around each of the brightest stars (centre and saturated radius from DS_inv1dCentre), the master
// is sampled on a polar grid (0.1 deg, 1 px) over rin .. rin + span (600 px); each ring is reduced to z = (value - ring median) /
// ring MAD noise, and the median over the rings gives an angular profile (a spike is present at every radius, a field
// star only at a few).  Both arms of a spike direction are added (angle mod 180), the stars are added, the profile is
// smoothed over 0.3 deg.  Directions = the ndir highest local maxima at least 8 deg apart (all those above 5 robust sd of
// the profile when ndir is not given; on the CDK and Moana masters the spikes stand at 7 to 27, the next peak at 3), refined by a parabola.
// opt.cross (vanes across the aperture, ndir not given): a cross spider, the strongest direction and the strongest peak
// within 10 deg of its perpendicular, whatever its height (the weaker axis of a cross falls below 5 sd on fainter
// masters: 6 and 1.8 sd on an H-alpha master with bright nebulosity, whose red master shows 12 and 10); below 3 sd its
// position is noise, and the perpendicular itself is taken (assumed: true), for the joint fit to refine (the axes of the
// other masters of that telescope are 90.03 to 90.10 deg apart).  Returns [{angle (0..180), z, assumed}] by decreasing strength.
function DS_spikeDirections(img, stars, opt) {
   var fw = opt.fw, span = opt.span || 600, NA = 3600, prof = new Float64Array(1800), s, i, k;
   for (s = 0; s < stars.length; s++) {
      var st = stars[s], rin = Math.max(2 * st.rs + 2 * fw, 4 * fw, 15), nr = Math.round(span);
      var Z = new Float64Array(NA * nr), ok = new Uint8Array(nr), ring = new Float64Array(NA), sc = new Float64Array(NA), nOk = 0;
      for (k = 0; k < nr; k++) {
         var r = rin + k, nf = 0;
         for (i = 0; i < NA; i++) {
            var u = i * Math.PI / 1800, v = DS_bilinear(img, st.cx + r * Math.cos(u), st.cy + r * Math.sin(u));
            ring[i] = v; if (v === v) nf++;
         }
         if (nf < 0.9 * NA) continue;
         var vals = [];
         for (i = 0; i < NA; i++) if (ring[i] === ring[i]) vals.push(ring[i]);
         var md = DS_arrMedian(vals), dv = [];
         for (i = 0; i < vals.length; i++) dv.push(Math.abs(vals[i] - md));
         var sd = 1.4826 * DS_arrMedian(dv) + 1e-30;
         for (i = 0; i < NA; i++) Z[i * nr + k] = ring[i] === ring[i] ? (ring[i] - md) / sd : NaN;
         ok[k] = 1; nOk++;
      }
      if (nOk < 20) continue;
      var col = new Float64Array(nr), pz = new Float64Array(NA);
      for (i = 0; i < NA; i++) {
         var m = 0;
         for (k = 0; k < nr; k++) if (ok[k] && Z[i * nr + k] === Z[i * nr + k]) col[m++] = Z[i * nr + k];
         pz[i] = m > 10 ? DS_median(col, 0, m, sc) : 0;
      }
      for (i = 0; i < 1800; i++) prof[i] += pz[i] + pz[i + 1800];
   }
   var sm = new Float64Array(1800);
   for (i = 0; i < 1800; i++) sm[i] = (prof[(i + 1799) % 1800] + prof[i] + prof[(i + 1) % 1800]) / 3;
   var dev = [], md2 = DS_arrMedian(sm);
   for (i = 0; i < 1800; i++) dev.push(Math.abs(sm[i] - md2));
   var nz = 1.4826 * DS_arrMedian(dev) + 1e-12, cand = [];
   for (i = 0; i < 1800; i++) {
      var best = true;
      for (k = -20; k <= 20 && best; k++) if (k !== 0 && sm[(i + k + 1800) % 1800] > sm[i]) best = false;
      if (best) cand.push(i);
   }
   cand.sort(function (a, b) { return sm[b] - sm[a]; });
   if (opt.cross && cand.length) {
      var perp = -1;
      for (i = 1; i < cand.length && perp < 0; i++) { var dc = Math.abs(cand[i] - cand[0]) / 10 % 180; if (Math.abs(Math.min(dc, 180 - dc) - 90) <= 10) perp = cand[i]; }
      cand = perp < 0 ? [cand[0]] : [cand[0], perp];
   }
   var out = [];
   for (i = 0; i < cand.length; i++) {
      var c = cand[i], far = true;
      for (k = 0; k < out.length; k++) { var d = Math.abs(c / 10 - out[k].angle) % 180; if (Math.min(d, 180 - d) < 8) far = false; }
      if (!far) continue;
      if (opt.cross ? false : opt.ndir ? out.length >= opt.ndir : (sm[c] - md2) < 5 * nz) break;
      var y0 = sm[(c + 1799) % 1800], y1 = sm[c], y2 = sm[(c + 1) % 1800], den = y0 - 2 * y1 + y2, dd = den < 0 ? 0.5 * (y0 - y2) / den : 0;
      out.push({ angle: ((c + DS_clip(dd, -0.5, 0.5)) / 10 + 180) % 180, z: (y1 - md2) / nz });
   }
   if (opt.cross && out.length && (out.length < 2 || out[1].z < 3)) {
      var a90 = (out[0].angle + 90) % 180;
      out[1] = { angle: a90, z: (sm[Math.round(a90 * 10) % 1800] - md2) / nz, assumed: true };
   }
   return out;
}

// Extent of a star's spike (prototype fit2dm.py radius_for): the last radius where the physical spike on its axis (table
// with the vane widths and plate spacing, blurred with the seeing) times the amplitude exceeds 0.3 sigma, plus 60 px,
// capped at cap; 0 when the spike never reaches 0.3 sigma.  The on-axis profile has the vane's sinc^2 ripples: a sidelobe
// near the threshold makes R jump between lobes for stars of similar brightness (the spike there is < 0.3 sigma anyway).
// tables: DS_SpikeTables with rmax >= cap; widths: [mm] (one per member kind, as the tables take them); sep in m.
function DS_starExtent(tables, widths, sep, ker, amp, sig, cap) {
   var T = tables.base(widths, sep, ker), j0 = Math.round(-T.t0 / T.dt), last = -1, i;
   for (i = 0; i < T.nr; i++) {
      var r = T.r0 + i * T.dr;
      if (r >= 0 && amp * T.data[i * T.nt + j0] > 0.3 * sig) last = r;
   }
   return last < 0 ? 0 : Math.min(cap, last + 60);
}
// Star finding and starting values on a master A (W x H): sky, brightest stars, seeing, spike directions; the 1-D inversion
// over 400 px of arm, the extent of the brightest star (capped at rmaxCap), the inversion again over that extent; each
// joint star's inner radius (from its saturated radius) and extent R.
// opt: {optics: {F, pix, D, eps, lam, kind ('full' | 'radial' | 'centred')}, double (double vanes), sepGuess (their plate
//       spacing in mm, approximate: the grid then stays within +-30 %; the 1-D profiles alone confuse 14.7 and 29 mm on the
//       Moana master, the double-plate fringes being smoothed by the along-arm median), ndir (number of spike
//       directions, found from the data when not given), nst (stars in the joint fit, 5), rmaxCap (1500 px), log, abort}
// Returns {bg, sig, max, fw, be, bright, dirs, axes, rmax, col, inv, stars: [{x, y, cx, cy, rs, rin, amp, R}]}.
function DS_findStars(A, W, H, opt) {
   var log = opt.log || function () {}, o = opt.optics, nst = opt.nst || 5, cap = opt.rmaxCap || 1500, i, k;
   var sky = DS_skyStats(A, W, H);
   log('sky ' + sky.bg.toPrecision(5) + ', noise ' + sky.sig.toPrecision(4) + ', maximum ' + sky.max.toPrecision(5));
   var B = DS_brightStars(A, W, H, sky.bg, sky.sig, 12);
   if (!B.stars.length) throw new Error('no star brighter than sky + 2000 sigma');
   var see = DS_seeing(A, W, H, sky.bg, sky.sig, sky.max, {});
   if (!(see.n > 0)) throw new Error('no unsaturated star for the seeing');
   log('seeing: Moffat FWHM ' + see.fwhm.toFixed(2) + ' px, beta ' + see.beta.toFixed(2) + ' (' + see.n + ' stars)');
   var img = { data: A, w: W, h: H, x0: 0, y0: 0 }, top = [];
   for (k = 0; k < Math.min(3, B.stars.length); k++) { var q = DS_inv1dCentre(img, B.stars[k].x, B.stars[k].y, sky.bg, 25); top.push({ cx: q.cx, cy: q.cy, rs: q.rs }); }
   var cross = o.kind === 'full' && !opt.ndir, dirs = DS_spikeDirections(img, top, { fw: see.fwhm, ndir: opt.ndir, cross: cross }), axes = [];
   if (!dirs.length) throw new Error('no spike direction found around the brightest stars');
   for (i = 0; i < dirs.length; i++) axes.push(dirs[i].angle);
   log('spike directions: ' + dirs.map(function (d) { return d.angle.toFixed(2) + ' deg (' + d.z.toFixed(0) + ' sd' + (d.assumed ? ', perpendicular assumed' : '') + ')'; }).join(', ') +
       (cross ? ' (vanes across the aperture: a cross, the second direction searched near the perpendicular)' : ''));
   if (cross && dirs.length > 1 && dirs[1].assumed) log('warning: the perpendicular spikes are weak (' + dirs[1].z.toFixed(1) + ' sd): taken at 90 deg from the first; ' +
       'set the number of spike directions if your spider is not a cross');
   var byFlux = B.stars.map(function (s, j) { return { s: s, j: j }; });
   byFlux.sort(function (a, b) { return b.s.flux - a.s.flux || a.j - b.j; });          // the prototype's fit1d order
   var cand = byFlux.map(function (q) { return { x: q.s.x, y: q.s.y, img: img }; });
   var sepRange = opt.double && opt.sepGuess ? [0.7 * opt.sepGuess, 1.3 * opt.sepGuess] : null;
   if (opt.double && !sepRange) log('warning: no plate spacing given for the double vanes: the inversion may return twice or half the spacing');
   function invert(rmax) {
      var col = DS_inv1dCollect(cand, { axes: axes, fw: see.fwhm, bg: sky.bg, sig: sky.sig, rmax: rmax, nst: nst, log: log });
      if (!col.stars.length) throw new Error('no star with measurable spike arms');
      var model = new DS_Inv1dModel({ F: o.F, pix: o.pix, D: o.D, eps: o.eps, lam: o.lam, kind: o.kind, rmax: rmax, fw: see.fwhm, be: see.beta, hc: col.hc, s0: col.s0, s1: col.s1 });
      return { col: col, inv: DS_inv1dFit(col, model, { double: opt.double, sig: sky.sig, log: log, abort: opt.abort, sepRange: sepRange }) };
   }
   var ker = [see.fwhm, see.beta], tabs = new DS_SpikeTables({ F: o.F, pix: o.pix, D: o.D, eps: o.eps, lam: o.lam, rmax: cap + 10, kind: o.kind });
   function extents(r) {
      var wv = o.kind === 'full' ? [r.inv.w, r.inv.w] : [r.inv.w], sp = (r.inv.sep || 0) * 1e-3, out = [];
      for (var j = 0; j < r.col.stars.length; j++) out.push(DS_starExtent(tabs, wv, sp, ker, r.inv.amps[j], sky.sig, cap));
      return out;
   }
   var r1 = invert(400), R1 = extents(r1), rmax = Math.max(400, Math.min(cap, Math.max.apply(null, R1)));
   log('first inversion over 400 px: vane width ' + r1.inv.w.toFixed(3) + ' mm; brightest spike to ' + rmax.toFixed(0) + ' px');
   var r2 = rmax > 400 ? invert(rmax) : r1, R2 = extents(r2), stars = [];
   rmax = Math.max(rmax, Math.max.apply(null, R2));                           // the tables and halos reach every star's extent
   for (k = 0; k < r2.col.stars.length; k++) {
      var cs = r2.col.stars[k];
      stars.push({ x: cs.x, y: cs.y, cx: cs.cx, cy: cs.cy, rs: cs.rs, rin: cs.rin, amp: r2.inv.amps[k], R: R2[k] });
   }
   log('inversion over ' + rmax.toFixed(0) + ' px: vane width ' + r2.inv.w.toFixed(3) + ' mm' + (opt.double ? ', plate spacing ' + r2.inv.sep.toFixed(2) + ' mm' : '') +
       '; stars ' + stars.map(function (s) { return '(' + s.cx.toFixed(0) + ', ' + s.cy.toFixed(0) + ') R ' + s.R.toFixed(0); }).join(', '));
   return { bg: sky.bg, sig: sky.sig, max: sky.max, fw: see.fwhm, be: see.beta, bright: B.stars, dirs: dirs, axes: axes, rmax: rmax, col: r2.col, inv: r2.inv, stars: stars };
}

// ---------------------------------------------------------------------------
// After the joint fit: the removed model (prototype sub2d.py, correct2d.py, halo_shared.py, spikes_inner.py,
// halo_refit.py, fitrays.py, fitstubs.py, writexisf.py).
//   1. spike model of every star: physics with its correction per arm, ramped from rin over 20 px, tapered to R;
//   2. the fainter stars' halos re-solved with the halo of the reference star (the brightest one at least 200 px from the
//      edges) scaled by their amplitude as prior, so that a faint star's halo does not absorb the nebula around it;
//   3. protected core radius r_c = max(saturated plateau + 1.5 fwhm, 2 fwhm, 0.6 rin), physics continued inward to r_c;
//   4. every halo re-solved from r_c (the reference star first, with its own smoothness prior; then the others with the
//      shared shape);
//   5. rays (fine angular structure of the halo) and 6. spike stubs (near-core excess along each arm) on the residuals;
//   7. removed = max(spikes + halo (faded over the last 15 % of its radius) + rays + stubs, 0) * (1 - g),
//      g = max over the stars of 1 inside r_c and (r / r_c)^-q outside (q = 10): the star's core is kept.
// ctx: {A (Float32Array, W x H), W, H, sig, bg0 (sky), fw (seeing FWHM), comps (DS_SpikeTables.components of the joint
//       fit), angles (main angle of each spike direction, deg), stars: [{cx, cy, amp, R, rin}], halos: [{Q, MMAX, cx, cy,
//       nodes, beta}] (joint fit), corr: [DS_armCorrect result or null per star], q (10), log, abort,
//       sampler(k, w, h, r) -> Uint8Array (optional: the pixels of star k's halo refit; default 60 / r density),
//       skyPrior (anchor each halo refit's sky to the annulus beyond the halo, DS_skyAnchor; off = the prototype)}
// ---------------------------------------------------------------------------
function DS_rectAround(cx, cy, h, W, H, plus1) {
   return { x0: Math.max(0, Math.floor(cx - h)), y0: Math.max(0, Math.floor(cy - h)),
            x1: Math.min(W, Math.floor(cx + h) + (plus1 ? 1 : 0)), y1: Math.min(H, Math.floor(cy + h) + (plus1 ? 1 : 0)) };
}
// Window of the master and of the model on a rectangle: A, E = A - M, coordinates and radius from (cx, cy).
function DS_postWindow(ctx, M, b, cx, cy) {
   var w = b.x1 - b.x0, h = b.y1 - b.y0, N = w * h, A = new Float64Array(N), E = new Float64Array(N), X = new Float64Array(N), Y = new Float64Array(N), r = new Float64Array(N), x, y;
   for (y = 0; y < h; y++) for (x = 0; x < w; x++) {
      var i = y * w + x, j = (b.y0 + y) * ctx.W + b.x0 + x;
      A[i] = ctx.A[j]; E[i] = A[i] - (M ? M[j] : 0); X[i] = b.x0 + x; Y[i] = b.y0 + y;
      r[i] = Math.sqrt((X[i] - cx) * (X[i] - cx) + (Y[i] - cy) * (Y[i] - cy));
   }
   return { b: b, w: w, h: h, N: N, A: A, E: E, X: X, Y: Y, r: r };
}
// Reference star: the largest amplitude among the stars at least 200 px from the edges (else among all).
function DS_refStar(stars, W, H) {
   var best = -1, k;
   for (k = 0; k < stars.length; k++) {
      var s = stars[k], e = Math.min(s.cx, s.cy, W - s.cx, H - s.cy);
      if (e >= 200 && (best < 0 || s.amp > stars[best].amp)) best = k;
   }
   if (best < 0) for (k = 0; k < stars.length; k++) if (best < 0 || stars[k].amp > stars[best].amp) best = k;
   return best;
}
// numpy.interp of y(x) at v (x increasing; clamped at the ends).
function DS_interp1(xs, ys, v) {
   var n = xs.length;
   if (v <= xs[0]) return ys[0];
   if (v >= xs[n - 1]) return ys[n - 1];
   var j = DS_searchLeft(xs, v) - 1;
   if (j < 0) j = 0;
   return ys[j] + (ys[j + 1] - ys[j]) * (v - xs[j]) / (xs[j + 1] - xs[j]);
}
// Prior of a fainter star's halo from the reference star's: m0 held near amp_k / amp_ref * m0_ref(r) (sd 20 % + s0 sigma)
// beyond rlim, the lopsided terms near 0 (sd 20 % of that + 0.1 sigma); elsewhere free within sd fIn (m0) and fM (m >= 1)
// times (level + sigma).  Returns {b0, psd} for DS_haloSolve.
function DS_sharedPrior(nodes, mmax, ampK, refHalo, ampRef, rlim, levN, sig, fIn, fM) {
   var n = nodes.length, nc = DS_haloNcols(n, mmax), pr0 = DS_haloParts(refHalo), lx = [], pred = [], j, m, part;
   for (j = 0; j < pr0.nodes.length; j++) lx.push(Math.log(pr0.nodes[j]));
   for (j = 0; j < n; j++) pred.push(nodes[j] < rlim ? NaN : ampK * DS_interp1(lx, pr0.m0, Math.log(nodes[j])) / ampRef);
   var b0 = new Float64Array(nc), psd = new Float64Array(nc - 3);
   for (j = 0; j < n - 1; j++) {
      if (pred[j] === pred[j]) { b0[j] = pred[j]; psd[j] = 0.2 * Math.abs(pred[j]) + 0.15 * sig; }
      else psd[j] = fIn * (levN[j] + sig);
   }
   var off = n - 1;
   for (m = 1; m <= mmax; m++) for (part = 0; part < 2; part++) {
      for (j = 0; j < n; j++) psd[off + j] = pred[j] === pred[j] ? 0.2 * Math.abs(pred[j]) + 0.1 * sig : fM * (levN[j] + sig);
      off += n;
   }
   return { b0: b0, psd: psd };
}
// 1. Spike model image (Float32Array W x H) of all stars: corrected arms, ramp and taper.
function DS_spikeImage(ctx) {
   var W = ctx.W, H = ctx.H, M = new Float32Array(W * H), k, x, y;
   for (k = 0; k < ctx.stars.length; k++) {
      var s = ctx.stars[k], b = DS_starBox(s, W, H), w = b.x1 - b.x0, xs = new Float64Array(w), ys = new Float64Array(w), out = new Float64Array(w);
      for (x = 0; x < w; x++) xs[x] = b.x0 + x;
      for (y = b.y0; y < b.y1; y++) {
         for (x = 0; x < w; x++) ys[x] = y;
         DS_starCorrModelAt(ctx.comps, s, ctx.corr ? ctx.corr[k] : null, xs, ys, out, false);
         for (x = 0; x < w; x++) M[y * W + b.x0 + x] += out[x];
      }
      if (ctx.abort && ctx.abort()) throw new Error('aborted');
   }
   return M;
}
// 2. Fainter stars' halos with the reference star's shape as prior (on their joint-fit nodes, all pixels).
function DS_haloShared(ctx, M) {
   var st = ctx.stars, ref = DS_refStar(st, ctx.W, ctx.H), out = [], k, i, sig = ctx.sig;
   for (k = 0; k < st.length; k++) {
      var hd = ctx.halos[k];
      if (k === ref) { out.push(hd); continue; }
      var s = st[k], nodes = hd.nodes, n = nodes.length, Rp = nodes[n - 1], P = DS_postWindow(ctx, M, DS_rectAround(s.cx, s.cy, Rp, ctx.W, ctx.H, true), s.cx, s.cy);
      var skyO = hd.beta[hd.beta.length - 3], sm = DS_box3(P.E, P.w, P.h), hold = new Float64Array(P.N), lev = new Float64Array(P.N), sm8 = new Uint8Array(P.N);
      for (i = 0; i < P.N; i++) {
         hold[i] = DS_haloEval(hd, P.X[i], P.Y[i]); lev[i] = Math.max(hold[i] - skyO, 0);
         sm8[i] = (sm[i] - hold[i]) > 3 * sig + 0.5 * lev[i] ? 1 : 0;
      }
      var starm = DS_dilateCross(sm8, P.w, P.h, 3), xs = [], ys = [], d = [], sdp = [];
      for (i = 0; i < P.N; i++) if (P.r[i] >= s.rin && P.r[i] <= Rp && !starm[i] && P.A[i] < 0.98) {
         xs.push(P.X[i]); ys.push(P.Y[i]); d.push(P.E[i]); sdp.push(sig * Math.sqrt(1 + lev[i] / ctx.bg0));
      }
      var parts = DS_haloParts(hd), levN = [];
      for (i = 0; i < n; i++) levN.push(Math.abs(parts.m0[i]));
      var pr = DS_sharedPrior(nodes, hd.MMAX, s.amp, ctx.halos[ref], st[ref].amp, st[ref].rin, levN, sig, 2.0, 1.0);
      var rows = DS_haloPriorRows(nodes, hd.MMAX, levN, sig, 0.3, 1e9);
      var beta = DS_haloSolve(nodes, hd.Q, hd.MMAX, s.cx, s.cy, xs, ys, d, sdp, rows, pr.b0, pr.psd, 6);
      out.push({ Q: hd.Q, MMAX: hd.MMAX, cx: hd.cx, cy: hd.cy, nodes: nodes, beta: Array.prototype.slice.call(beta) });
      if (ctx.abort && ctx.abort()) throw new Error('aborted');
   }
   return { halos: out, ref: ref };
}
// 3. Protected core radius of every star; the physical spike added back between r_c and the end of the ramp (in M).
function DS_protectCores(ctx, M) {
   var rc = [], plat = [], k, i;
   for (k = 0; k < ctx.stars.length; k++) {
      var s = ctx.stars[k], h = Math.floor(s.rin + 25), P = DS_postWindow(ctx, null, DS_rectAround(s.cx, s.cy, h, ctx.W, ctx.H, true), s.cx, s.cy), pk = -Infinity, pl = -Infinity;
      for (i = 0; i < P.N; i++) if (P.r[i] < 5 && P.A[i] > pk) pk = P.A[i];
      for (i = 0; i < P.N; i++) if (P.A[i] >= 0.97 * pk && P.r[i] < s.rin && P.r[i] > pl) pl = P.r[i];
      var c = DS_protectedCore(pl, ctx.fw, s.rin), ph = new Float64Array(P.N);
      rc.push(c); plat.push(pl);
      DS_spikesAt(ctx.comps, s.amp, s.cx, s.cy, P.X, P.Y, ph);
      for (i = 0; i < P.N; i++) {
         if (P.r[i] < c) continue;
         var add = ph[i] * (1 - DS_clip((P.r[i] - s.rin) / 20, 0, 1));
         if (add !== 0) M[P.Y[i] * ctx.W + P.X[i]] += add;
      }
   }
   return { rc: rc, plateau: plat };
}
// Sky anchor of a star's halo refit (not in the prototype): the annulus Rp .. 1.3 Rp beyond the halo, in 16 sectors of
// angle; each sector's median of master - spike models, at the mean position of its pixels, pulls the sky plane (offset
// and both gradients) with sd = the median's noise and 0.05 sigma for slow sky structure.  Without it, a star near the
// image edge (half its halo outside) trades its sky plane, level and tilt, for a slow halo tail: the Moana master's
// brightest star (56 px from the edge) lost 0.2 sigma of sky over its whole halo.  Sectors with < 50 pixels are skipped;
// null without any.  Returns [{sky, mdx, mdy, sd, n}].
function DS_skyAnchor(ctx, M, s, Rp, sig) {
   var b = DS_rectAround(s.cx, s.cy, 1.3 * Rp, ctx.W, ctx.H, true), NS = 16, v = [], sx = [], sy = [], q, x, y, out = [];
   for (q = 0; q < NS; q++) { v.push([]); sx.push(0); sy.push(0); }
   for (y = b.y0; y < b.y1; y++) for (x = b.x0; x < b.x1; x++) {
      var dx = x - s.cx, dy = y - s.cy, r = Math.sqrt(dx * dx + dy * dy);
      if (r < Rp || r >= 1.3 * Rp) continue;
      var ph = Math.atan2(dy, dx) + Math.PI, k = Math.min(NS - 1, Math.floor(ph * NS / (2 * Math.PI))), j = y * ctx.W + x;
      v[k].push(ctx.A[j] - M[j]); sx[k] += dx; sy[k] += dy;
   }
   for (q = 0; q < NS; q++) {
      var n = v[q].length;
      if (n < 50) continue;
      out.push({ sky: DS_arrMedian(v[q]), mdx: sx[q] / n, mdy: sy[q] / n, sd: Math.sqrt(1.2533 * 1.2533 * sig * sig / n + 0.05 * 0.05 * sig * sig), n: n });
   }
   return out.length ? out : null;
}
// Default sampling of the halo refit: density min(1, 60 / r) (DS_rng, seeded by the star index).
function DS_haloSampler(k, w, h, r) {
   var rnd = DS_rng(1000 + k), m = new Uint8Array(w * h), i;
   for (i = 0; i < w * h; i++) m[i] = rnd() < Math.min(1, 60 / Math.max(r[i], 1)) ? 1 : 0;
   return m;
}
// 4. Every halo re-solved from its protected core radius, held to a shared profile where it is faint.
// 0.9 fitted each halo freely (hat functions in log r times harmonics m <= 4): that flexibility took 88-96 % of a
// synthetic nebula blob put next to a star (NGC 1760 Red master), and erased the real H-alpha and SII filaments around
// the stars; priors per coefficient cannot stop it, thousands of pixels inform each one.  Now:
// - the shared profile K(r) of the master (per unit spike amplitude): ring medians of the master minus the spike model
//   and the sky, off the spike corridors, of the fitted stars, each star scaled to the brightest over the radii where both
//   halos are above 3 sigma, amplitude-weighted median per ring, a power-law tail fitted beyond 100 px used beyond 150 px;
// - the halo of a star: K times its amplitude (prior 1 +- 0.15), a lopsided and an elliptical term (m = 1, 2, prior
//   +- 0.15 of K) and two radial shape terms (tilt and curvature in log r, prior +- 0.3; the fainter stars fall more
//   steeply than the brightest near the core), plus the free hat deviations of 0.9 only where the halo is above
//   T = 10 sigma (sd 20 % of the level for m = 0, 30 % for m >= 1; elsewhere 0.001 sigma);
// - fitted only where the halo is above 1 sigma (or out to twice the core): beyond, it is the profile scaled by the
//   amplitude found where the halo is bright.  Fitted over all pixels, the amplitude itself absorbed the nebula (an
//   H-alpha star in a filament came out at 5.5 times the profile); fitted above 3 sigma only, the faint stars of the
//   Moana master were fitted to 2 r_c and left dark rings of 0.6 sigma beyond;
// - the sky plane from the sky anchor alone.
// On the injected blobs of the NGC 1760 Red master: 1.8, 12 and 6 % absorbed (0.9: 91, 93, 88 %), rays included.
var DS_HALO2 = { T: 10, Tfit: 1, amp: 0.15, asym: 0.15, shape: 0.3, d0: 0.2, d1: 0.3, tail0: 100, tail1: 150, rayT: 5 };
function DS_kernelProfile(ctx, M, halosS, rc) {
   var W = ctx.W, H = ctx.H, sig = ctx.sig, edges = [8], i, k, x, y, g;
   while (edges[edges.length - 1] < 2300) edges.push(edges[edges.length - 1] * 1.133);
   var nb = edges.length - 1, lge = Math.log(1.133), cu = [], su = [], profs = [], amps = [];
   for (g = 0; g < ctx.angles.length; g++) { cu.push(Math.cos(ctx.angles[g] * Math.PI / 180)); su.push(Math.sin(ctx.angles[g] * Math.PI / 180)); }
   for (k = 0; k < ctx.stars.length; k++) {
      var s = ctx.stars[k], Rp = halosS[k].nodes[halosS[k].nodes.length - 1], an = DS_skyAnchor(ctx, M, s, Rp, sig), c = [0, 0, 0];
      if (an) {   // weighted plane through the sector medians
         var N9 = new Float64Array(9), rh = new Float64Array(3);
         for (i = 0; i < an.length; i++) { var v = [1, an[i].mdx / 1000, an[i].mdy / 1000], w = 1 / (an[i].sd * an[i].sd), a1, a2;
            for (a1 = 0; a1 < 3; a1++) { rh[a1] += w * v[a1] * an[i].sky; for (a2 = 0; a2 < 3; a2++) N9[a1 * 3 + a2] += w * v[a1] * v[a2]; } }
         for (i = 0; i < 3; i++) N9[i * 4] += 1e-12 / (sig * sig);
         c = DS_solveSPD(N9, 3, rh);
      }
      var bins = []; for (i = 0; i < nb; i++) bins.push([]);
      var b = DS_rectAround(s.cx, s.cy, Rp, W, H, true), rnd = DS_rng(77 + k), r0 = 1.5 * rc[k];
      for (y = b.y0; y < b.y1; y++) for (x = b.x0; x < b.x1; x++) {
         var dx = x - s.cx, dy = y - s.cy, r = Math.sqrt(dx * dx + dy * dy);
         if (r < r0 || r >= Rp || rnd() > Math.min(1, 300 / r)) continue;
         var lat = 1e9; for (g = 0; g < cu.length; g++) lat = Math.min(lat, Math.abs(-dx * su[g] + dy * cu[g]));
         if (lat < Math.max(3 * ctx.fw, 0.035 * r)) continue;
         var ib = Math.floor(Math.log(r / 8) / lge); if (ib < 0 || ib >= nb) continue;
         var j = y * W + x; bins[ib].push(ctx.A[j] - M[j] - (c[0] + c[1] * dx / 1000 + c[2] * dy / 1000));
      }
      var pr = [];
      for (i = 0; i < nb; i++) pr.push(bins[i].length > 200 ? DS_arrMedian(bins[i]) / s.amp : NaN);
      profs.push(pr); amps.push(s.amp);
   }
   // align the stars' profiles to the brightest one's, over the radii where both halos are above 3 sky sigma
   var kr = 0; for (k = 1; k < amps.length; k++) if (amps[k] > amps[kr]) kr = k;
   var scl = [];
   for (k = 0; k < profs.length; k++) {
      var rr = [];
      for (i = 0; i < nb; i++) if (profs[k][i] * amps[k] >= 3 * sig && profs[kr][i] * amps[kr] >= 3 * sig) rr.push(Math.log(profs[k][i] / profs[kr][i]));
      scl.push(rr.length >= 2 ? Math.exp(DS_arrMedian(rr)) : 1);
   }
   if (ctx.log) ctx.log('shared halo profile from ' + profs.length + ' stars (scale of each to the brightest: ' + scl.map(function (v) { return v.toFixed(2); }).join(', ') + ')');
   for (k = 0; k < profs.length; k++) for (i = 0; i < nb; i++) profs[k][i] /= scl[k];
   var lr = [], lk = [];
   for (i = 0; i < nb; i++) {   // amplitude-weighted median over the stars
      var v2 = [];
      for (k = 0; k < profs.length; k++) if (profs[k][i] === profs[k][i]) v2.push([profs[k][i], amps[k]]);
      if (!v2.length) continue;
      v2.sort(function (p, q) { return p[0] - q[0]; });
      var tot = 0, acc = 0, med = v2[0][0]; for (k = 0; k < v2.length; k++) tot += v2[k][1];
      for (k = 0; k < v2.length; k++) { acc += v2[k][1]; if (acc >= tot / 2) { med = v2[k][0]; break; } }
      if (med > 0) { lr.push(Math.log(Math.sqrt(edges[i] * edges[i + 1]))); lk.push(Math.log(med)); }
   }
   var sm = []; for (i = 0; i < lk.length; i++) sm.push((lk[Math.max(0, i - 1)] + lk[i] + lk[Math.min(lk.length - 1, i + 1)]) / 3);
   // parametric outer tail: a power law fitted to the bins beyond DS_HALO2.tail0 px, used beyond DS_HALO2.tail1 px
   var sx = 0, sy = 0, sxx = 0, sxy = 0, nn = 0;
   for (i = 0; i < lr.length; i++) if (lr[i] >= Math.log(DS_HALO2.tail0)) { sx += lr[i]; sy += sm[i]; sxx += lr[i] * lr[i]; sxy += lr[i] * sm[i]; nn++; }
   var slope = nn >= 3 ? (nn * sxy - sx * sy) / (nn * sxx - sx * sx) : -3, icpt = nn >= 3 ? (sy - slope * sx) / nn : 0;
   slope = Math.min(slope, -2);
   var t1 = Math.log(DS_HALO2.tail1);
   if (nn < 3) { icpt = DS_interp1(lr, sm, t1) - slope * t1; }
   return { lr: lr, lk: sm, s0: lr.length > 1 ? DS_clip((sm[1] - sm[0]) / (lr[1] - lr[0]), -8, -1) : -3, t1: t1, slope: slope, icpt: icpt,
            join: DS_interp1(lr, sm, t1) - (slope * t1 + icpt) };
}
function DS_kernelAt(KP, r) {
   var u = Math.log(Math.max(r, 1));
   if (u < KP.lr[0]) return Math.exp(KP.lk[0] + KP.s0 * (u - KP.lr[0]));
   if (u > KP.t1) return Math.exp(KP.icpt + KP.slope * u + KP.join);
   return Math.exp(DS_interp1(KP.lr, KP.lk, u));
}
function DS_haloRefit(ctx, M, halosS, ref, rc) {
   var st = ctx.stars, sig = ctx.sig, out = [], k, i, j, a, b, log = ctx.log || function () {};
   var KP = DS_kernelProfile(ctx, M, halosS, rc);
   for (k = 0; k < st.length; k++) {
      var s = st[k], hd = halosS[k], Rp = hd.nodes[hd.nodes.length - 1], nodes = DS_haloNodes(rc[k], Rp * 1.0001, hd.Q), n = nodes.length, mmax = hd.MMAX;
      var Kn = [], sl = [];
      for (j = 0; j < n; j++) Kn.push(s.amp * DS_kernelAt(KP, nodes[j]));
      for (j = 0; j < n - 1; j++) sl.push(DS_clip(-Math.log(Kn[j + 1] / Kn[j]) / Math.log(hd.Q), 0, 8));
      sl.push(sl[n - 2]);
      var P = DS_postWindow(ctx, M, DS_rectAround(s.cx, s.cy, Rp, ctx.W, ctx.H, true), s.cx, s.cy), skyO = hd.beta[hd.beta.length - 3];
      var sm = DS_box3(P.E, P.w, P.h), lev = new Float64Array(P.N), m8 = new Uint8Array(P.N), amax = -Infinity;
      for (i = 0; i < P.N; i++) {
         var hold = DS_haloEvalExt(hd, P.X[i], P.Y[i], rc[k]);
         lev[i] = Math.max(hold - skyO, 0); m8[i] = (sm[i] - hold) > 3 * sig + 0.5 * lev[i] ? 1 : 0;
         if (P.A[i] > amax) amax = P.A[i];
      }
      var starm = DS_dilateCross(m8, P.w, P.h, 3), keep = (ctx.sampler || DS_haloSampler)(k, P.w, P.h, P.r);
      var nc0 = DS_haloNcols(n, mmax), NC = nc0 + 7, idx = new Int32Array(64), val = new Float64Array(64), ampE = 1, pass, sol = null, rfit = 0, rmaxGate = 0, U = [], anchor = null;
      // the fitted radius from the halo measured in the image: per node, the lower quartile of the master minus the spikes
      // and the sky over its ring (stars masked; a nebula filament over part of the ring barely moves it), out to the
      // first node under Tfit sigma.  From K amp instead, the fainter stars of the Moana master (3.2-3.5 times the profile)
      // were fitted to 2 r_c only and left dark rings of 0.6 sigma; from the amplitude of a first fit, an H-alpha star in a
      // filament (5 times the profile) widened its fit and took the filament.
      var qv = [];
      for (j = 0; j < n; j++) qv.push([]);
      for (i = 0; i < P.N; i++) {
         if (starm[i] || P.r[i] < rc[k] || P.r[i] > Rp) continue;
         var uq = Math.log(P.r[i] / nodes[0]) / Math.log(hd.Q), jq = Math.round(uq);
         if (jq >= 0 && jq < n && Math.abs(uq - jq) < 0.5) qv[jq].push(P.E[i] - DS_haloSky(hd, P.X[i], P.Y[i]));
      }
      rfit = 2 * rc[k];
      for (j = 0; j < n; j++) {
         if (qv[j].length < 20) continue;
         var qs = qv[j].sort(function (p, q) { return p - q; }), q25 = qs[Math.floor(0.25 * (qs.length - 1))];
         if (q25 < DS_HALO2.Tfit * sig) break;
         if (nodes[j] > rfit) rfit = nodes[j];
      }
      for (pass = 0; pass < 1; pass++) {
         var Kl = []; for (j = 0; j < n; j++) Kl.push(Math.max(ampE, 0.2) * Kn[j]);
         var sel = [];
         for (i = 0; i < P.N; i++) if (P.r[i] >= rc[k] && P.r[i] <= Math.min(Rp, rfit) && !starm[i] && P.A[i] < 0.98 * amax && keep[i]) sel.push(i);
         var Nn = new Float64Array(NC * NC), pr = new Float64Array(NC);
         // priors: smoothness of the deviations, sky anchor, gated deviation sizes, profile amplitude, asymmetry and shape
         var rows = DS_haloPriorRows(nodes, mmax, Kl, sig, 0.3, Infinity);
         anchor = ctx.skyPrior ? DS_skyAnchor(ctx, M, s, Rp, sig) : null;
         if (anchor) for (j = 0; j < anchor.length; j++) { var an = anchor[j]; rows.push({ idx: [nc0 - 3, nc0 - 2, nc0 - 1], val: [1 / an.sd, an.mdx / 1000 / an.sd, an.mdy / 1000 / an.sd], t: an.sky / an.sd }); }
         DS_addRowsNormal(Nn, NC, rows);
         for (a = 0; a < rows.length; a++) if (rows[a].t !== undefined) for (b = 0; b < rows[a].idx.length; b++) pr[rows[a].idx[b]] += rows[a].val[b] * rows[a].t;
         var gate = [];
         rmaxGate = 0;
         for (j = 0; j < n; j++) { gate.push(Kl[j] >= DS_HALO2.T * sig ? 1 : 0); if (gate[j]) rmaxGate = nodes[j]; }
         var addDiag = function (c, mu, sd) { Nn[c * NC + c] += 1 / (sd * sd); pr[c] += mu / (sd * sd); };
         for (j = 0; j < n - 1; j++) addDiag(j, 0, DS_HALO2.d0 * Kl[j] * gate[j] + 1e-3 * sig);
         for (a = 0; a < 2 * mmax; a++) for (j = 0; j < n; j++) addDiag(n - 1 + a * n + j, 0, DS_HALO2.d1 * Kl[j] * gate[j] + 1e-3 * sig);
         addDiag(nc0, 1, DS_HALO2.amp); for (a = 1; a < 5; a++) addDiag(nc0 + a, 0, DS_HALO2.asym); addDiag(nc0 + 5, 0, DS_HALO2.shape); addDiag(nc0 + 6, 0, DS_HALO2.shape);
         var r0s = Math.max(rmaxGate, 2 * rc[k]);
         U = [];
         for (j = 0; j < n; j++) U.push(Math.log(Math.min(nodes[j], rfit) / r0s) / Math.LN10);   // shape held constant beyond the fitted radius
         // pixel rows: the hat entries, then the 7 profile columns as weighted sums of the hat entries
         var NS = sel.length, RI = new Int32Array(NS * 32), RV = new Float64Array(NS * 32), RN = new Uint8Array(NS), d = new Float64Array(NS), sdp = new Float64Array(NS);
         for (a = 0; a < NS; a++) {
            i = sel[a]; var kk = DS_haloRow(nodes, hd.Q, mmax, s.cx, s.cy, P.X[i], P.Y[i], idx, val, sl), kc = [0, 0, 0, 0, 0, 0, 0];
            for (b = 0; b < kk; b++) {
               RI[a * 32 + b] = idx[b]; RV[a * 32 + b] = val[b];
               if (idx[b] < n - 1) { kc[0] += val[b] * Kn[idx[b]]; kc[5] += val[b] * Kn[idx[b]] * U[idx[b]]; kc[6] += val[b] * Kn[idx[b]] * U[idx[b]] * U[idx[b]]; }
               else if (idx[b] < nc0 - 3) { var off = idx[b] - (n - 1), blk = Math.floor(off / n); if (blk < 4) kc[blk + 1] += val[b] * Kn[off % n]; }
            }
            for (b = 0; b < 7; b++) { RI[a * 32 + kk + b] = nc0 + b; RV[a * 32 + kk + b] = kc[b]; }
            RN[a] = kk + 7; d[a] = P.E[i]; sdp[a] = sig * Math.sqrt(1 + lev[i] / ctx.bg0);
         }
         var wgt = new Float64Array(NS), it;
         for (a = 0; a < NS; a++) wgt[a] = 1;
         for (it = 0; it < 6; it++) {
            var Am = new Float64Array(Nn), rhs = new Float64Array(pr);
            for (a = 0; a < NS; a++) {
               var w = wgt[a] / (sdp[a] * sdp[a]), o = a * 32, m = RN[a];
               for (b = 0; b < m; b++) { var ia = RI[o + b], va = RV[o + b] * w; rhs[ia] += va * d[a]; for (var c = 0; c < m; c++) Am[ia * NC + RI[o + c]] += va * RV[o + c]; }
            }
            sol = DS_solveSPD(Am, NC, rhs);
            for (a = 0; a < NS; a++) { var sv = 0, o2 = a * 32; for (b = 0; b < RN[a]; b++) sv += sol[RI[o2 + b]] * RV[o2 + b]; var z = (d[a] - sv) / sdp[a] / 3; wgt[a] = 1 / (1 + z * z); }
         }
         ampE = sol[nc0];
      }
      var beta = [];
      for (j = 0; j < nc0; j++) beta.push(sol[j]);
      for (j = 0; j < n - 1; j++) beta[j] += (sol[nc0] + sol[nc0 + 5] * U[j] + sol[nc0 + 6] * U[j] * U[j]) * Kn[j];
      for (a = 0; a < 4; a++) for (j = 0; j < n; j++) beta[n - 1 + a * n + j] += sol[nc0 + 1 + a] * Kn[j];
      // beyond the fitted radius, the halo capped by the ring median of the master minus the spikes and the sky: the cap
      // can only lower it (it cannot take a nebula), and stops the profile from being subtracted where the star's halo
      // falls faster than it (the fainter stars of the Moana master: dark rings of 0.6 sigma at 3-4 r_c otherwise)
      var jr = -1;
      for (j = 0; j < n - 1; j++) if (nodes[j] <= rfit) jr = j;
      for (j = jr + 1; j < n - 1; j++) {
         if (qv[j].length < 20 || !(beta[j] > 0)) continue;
         var cap = DS_clip(DS_arrMedian(qv[j]) / beta[j], 0, 1);
         if (cap < 1) { beta[j] *= cap; for (a = 0; a < 2 * mmax; a++) beta[n - 1 + a * n + j] *= cap; }
      }
      log('halo of star ' + k + ': ' + sol[nc0].toFixed(2) + ' x the shared profile (lopsided ' + Math.sqrt(sol[nc0 + 1] * sol[nc0 + 1] + sol[nc0 + 2] * sol[nc0 + 2]).toFixed(2) +
          ', elliptical ' + Math.sqrt(sol[nc0 + 3] * sol[nc0 + 3] + sol[nc0 + 4] * sol[nc0 + 4]).toFixed(2) + ', shape ' + sol[nc0 + 5].toFixed(2) + '/' + sol[nc0 + 6].toFixed(2) +
          '), free to ' + rmaxGate.toFixed(0) + ' px, fitted to ' + rfit.toFixed(0) + ' px');
      out[k] = { Q: hd.Q, MMAX: mmax, cx: hd.cx, cy: hd.cy, nodes: nodes, slopes: sl, beta: beta, skyAnchor: anchor, gateR: rmaxGate, fitR: rfit, amp: sol[nc0] };
   }
   return out;
}
// Halo above the star's sky plane (the plane taken at the star's centre, as the prototype), continued inward to r_c.
function DS_haloAbove(hd, s, x, y, rc) {
   var b = hd.beta, L = b.length;
   return DS_haloEvalExt(hd, x, y, rc) - (b[L - 3] + b[L - 2] * (x - s.cx) / 1000 + b[L - 1] * (y - s.cy) / 1000);
}
// 5. Rays of every star.
function DS_raysAll(ctx, M, halos, rc) {
   var out = [], excl = Math.max(2 * ctx.fw, 5), sig = ctx.sig, k, i, g, cu = [], su = [];
   for (g = 0; g < ctx.angles.length; g++) { cu.push(Math.cos(ctx.angles[g] * Math.PI / 180)); su.push(Math.sin(ctx.angles[g] * Math.PI / 180)); }
   for (k = 0; k < ctx.stars.length; k++) {
      var s = ctx.stars[k], hd = halos[k], rin = Math.floor(rc[k]), pr = DS_haloParts(hd), top = -Infinity;
      for (i = 0; i < pr.nodes.length; i++) if (pr.m0[i] / sig >= 2.0 && pr.nodes[i] > top) top = pr.nodes[i];
      var rmax = Math.min(300, Math.max(2 * rin, top > -Infinity ? top : 2 * rin)), h = Math.floor(rmax * 1.3) + 5;
      var P = DS_postWindow(ctx, M, DS_rectAround(s.cx, s.cy, h, ctx.W, ctx.H, false), s.cx, s.cy);
      var halo = new Float64Array(P.N), E = new Float64Array(P.N), near = new Float64Array(P.N), m8 = new Uint8Array(P.N);
      for (i = 0; i < P.N; i++) {
         var hj = DS_haloEvalExt(hd, P.X[i], P.Y[i], rc[k]);
         halo[i] = DS_haloAbove(hd, s, P.X[i], P.Y[i], rc[k]); E[i] = P.E[i] - hj;
         var dx = P.X[i] - s.cx, dy = P.Y[i] - s.cy, nr = 1e9;
         for (g = 0; g < cu.length; g++) nr = Math.min(nr, Math.abs(-dx * su[g] + dy * cu[g]));
         near[i] = nr;
      }
      var sm = DS_box3(E, P.w, P.h);
      for (i = 0; i < P.N; i++) m8[i] = sm[i] > 4 * sig * Math.sqrt(1 + Math.max(halo[i], 0) / ctx.bg0) / 3 + 0.5 * Math.max(halo[i], 0) ? 1 : 0;
      var starm = DS_dilateCross(m8, P.w, P.h, 2), use = new Uint8Array(P.N);
      for (i = 0; i < P.N; i++) use[i] = (near[i] > excl && !(starm[i] && near[i] > excl) && P.A[i] < 0.98) ? 1 : 0;
      // angle bins: about 2 px of arc at the first node (pi rin, at least 72), more for a bright halo: times
      // sqrt(halo at twice the first node / 25 sigma), at most 360.  The spokes left by 0.9 around the brightest star were
      // 1.5-3 deg wide, finer than its 5 deg bins.
      var l2 = 0;
      for (i = 0; i < pr.nodes.length; i++) if (pr.nodes[i] <= 2 * rin) l2 = pr.m0[i] / sig;
      var nphi = Math.round(DS_clip(Math.PI * rin * Math.max(1, Math.sqrt(Math.max(l2, 0) / 25)), 72, 360));
      var R = DS_raysFit(E, use, halo, P.w, P.h, P.b.x0, P.b.y0, s.cx, s.cy, rin, rmax, sig, ctx.bg0, nphi);
      // where the halo is under DS_HALO2.rayT = 5 sigma, the rays keep only their azimuthal mean (a radial correction
      // of the halo) and their fine angular structure (m > 8, narrower than about 20 deg: the spokes); their broad
      // lopsided part would take a nebula patch next to the star (0.10 tests: 24 % of a blob 6 r_c from a star by the
      // rays alone).  Full rays above 5 sigma, blended down to 2.5 sigma.  From 10 sigma instead, a dark ring of 0.5
      // sigma at 30 px around the second star of the Moana master (its lopsided halo there needs them).
      var lx = [], q, bb, mm;
      for (i = 0; i < pr.nodes.length; i++) lx.push(Math.log(pr.nodes[i]));
      for (q = 0; q < R.nodes.length; q++) {
         var wq = DS_clip((DS_interp1(lx, pr.m0, Math.log(R.nodes[q])) / sig - DS_HALO2.rayT / 2) / (DS_HALO2.rayT / 2), 0, 1);
         if (wq >= 1) continue;
         var NP = R.nphi, col = [];
         for (bb = 0; bb < NP; bb++) col.push(R.C[bb][q]);
         for (mm = 1; mm <= 8; mm++) {
            var ca = 0, sa = 0;
            for (bb = 0; bb < NP; bb++) { var ph = (bb + 0.5) * 2 * Math.PI / NP; ca += R.C[bb][q] * Math.cos(mm * ph); sa += R.C[bb][q] * Math.sin(mm * ph); }
            ca *= 2 / NP; sa *= 2 / NP;
            for (bb = 0; bb < NP; bb++) { var ph2 = (bb + 0.5) * 2 * Math.PI / NP; col[bb] -= (1 - wq) * (ca * Math.cos(mm * ph2) + sa * Math.sin(mm * ph2)); }
         }
         for (bb = 0; bb < NP; bb++) R.C[bb][q] = col[bb];
      }
      out.push(R);
   }
   return out;
}
// 6. Spike stubs of every arm of every star.
function DS_stubsAll(ctx, M, halos, rc, rays) {
   var out = [], sig = ctx.sig, k, i, g, sd;
   for (k = 0; k < ctx.stars.length; k++) {
      var s = ctx.stars[k], hd = halos[k], rin = Math.floor(rc[k]), rmax = Math.max(60, 3 * rin), h = Math.floor(rmax * 1.4) + 45;
      var P = DS_postWindow(ctx, M, DS_rectAround(s.cx, s.cy, h, ctx.W, ctx.H, false), s.cx, s.cy);
      var lvl = new Float64Array(P.N), E = new Float64Array(P.N), m8 = new Uint8Array(P.N);
      for (i = 0; i < P.N; i++) {
         var hj = DS_haloEvalExt(hd, P.X[i], P.Y[i], rc[k]), mj = P.A[i] - P.E[i];
         lvl[i] = DS_haloAbove(hd, s, P.X[i], P.Y[i], rc[k]) + mj;
         E[i] = P.E[i] - hj - DS_raysEval(rays[k], P.X[i], P.Y[i]);
      }
      var sm = DS_box3(E, P.w, P.h);
      for (i = 0; i < P.N; i++) m8[i] = sm[i] > 4 * sig * Math.sqrt(1 + Math.max(lvl[i], 0) / ctx.bg0) / 3 + 0.5 * Math.max(lvl[i], 0) ? 1 : 0;
      var starm = DS_dilateCross(m8, P.w, P.h, 2), use = new Uint8Array(P.N), list = [];
      for (i = 0; i < P.N; i++) use[i] = (!starm[i] && P.A[i] < 0.98) ? 1 : 0;
      for (g = 0; g < ctx.angles.length; g++) for (sd = 0; sd < 2; sd++)
         list.push(DS_stubsFit(E, use, lvl, P.w, P.h, P.b.x0, P.b.y0, s.cx, s.cy, ctx.angles[g] + 180 * sd, rin, rmax, sig, ctx.bg0, ctx.fw));
      out.push(list);
   }
   return out;
}
// 7. Removed image (in place of M): spikes + halo + rays + stubs, clipped at 0, times 1 - g (core kept).
// Hp (optional, Float32Array W x H of zeros): receives the halo part (halo + rays) of the removed image, tapered as the
// whole and at most the whole; the spike part is then M - Hp.
function DS_assemble(ctx, M, halos, rc, rays, stubs, Hp) {
   var W = ctx.W, H = ctx.H, q = ctx.q || 10, boxes = [], k, i, x, y;
   for (k = 0; k < ctx.stars.length; k++) {
      var s = ctx.stars[k], hd = halos[k], Rp = hd.nodes[hd.nodes.length - 1], b = DS_rectAround(s.cx, s.cy, Rp, W, H, true), inner = [rc[k], DS_haloInwardSlope(hd)];
      boxes.push(b);
      for (y = b.y0; y < b.y1; y++) for (x = b.x0; x < b.x1; x++) {
         var dx = x - s.cx, dy = y - s.cy, r = Math.sqrt(dx * dx + dy * dy);
         var hv = DS_haloAbove(hd, s, x, y, rc[k]) * DS_clip((Rp - r) / (0.15 * Rp), 0, 1) + DS_raysEval(rays[k], x, y, inner), v = hv;
         for (i = 0; i < stubs[k].length; i++) v += DS_stubsEval(stubs[k][i], x, y, inner);
         M[y * W + x] += DS_f32(v);
         if (Hp) Hp[y * W + x] += DS_f32(hv);
      }
   }
   for (y = 0; y < H; y++) {
      var act = [];
      for (k = 0; k < boxes.length; k++) if (y >= boxes[k].y0 && y < boxes[k].y1) act.push(k);
      for (x = 0; x < W; x++) {
         var j = y * W + x, T = M[j] > 0 ? M[j] : 0, G = 0;
         for (i = 0; i < act.length; i++) {
            var bk = boxes[act[i]];
            if (x < bk.x0 || x >= bk.x1) continue;
            var sk = ctx.stars[act[i]], ddx = x - sk.cx, ddy = y - sk.cy, rr = Math.sqrt(ddx * ddx + ddy * ddy), c = rc[act[i]];
            var g = DS_f32(rr < c ? 1 : Math.pow(Math.max(rr, c) / c, -q));
            if (g > G) G = g;
         }
         M[j] = T * DS_f32(1 - G);
         if (Hp) { var hp = Hp[j] > 0 ? Hp[j] * DS_f32(1 - G) : 0; Hp[j] = hp < M[j] ? hp : M[j]; }
      }
   }
   return M;
}
// The whole chain after the joint fit.  ctx.splitHalo: also return the halo part of the removed image (haloPart).
// Returns {removed (Float32Array W x H), haloPart (Float32Array or null), rc, plateau, ref, halos, rays, stubs}.
function DS_removedModel(ctx) {
   var log = ctx.log || function () {}, t0 = Date.now();
   var M = DS_spikeImage(ctx);
   log('spike model of ' + ctx.stars.length + ' stars (' + ((Date.now() - t0) / 1000).toFixed(1) + ' s)');
   var hs = DS_haloShared(ctx, M);
   log('halos of the fainter stars held at the shape of star ' + hs.ref + ' (' + ((Date.now() - t0) / 1000).toFixed(1) + ' s)');
   var cores = DS_protectCores(ctx, M);
   log('protected cores: ' + cores.rc.map(function (v) { return v.toFixed(1); }).join(', ') + ' px');
   var halos = DS_haloRefit(ctx, M, hs.halos, hs.ref, cores.rc);
   log('halos refitted from the protected cores (' + ((Date.now() - t0) / 1000).toFixed(1) + ' s)');
   var rays = DS_raysAll(ctx, M, halos, cores.rc), stubs = DS_stubsAll(ctx, M, halos, cores.rc, rays);
   log('rays and spike stubs (' + ((Date.now() - t0) / 1000).toFixed(1) + ' s)');
   var Hp = ctx.splitHalo ? new Float32Array(ctx.W * ctx.H) : null;
   DS_assemble(ctx, M, halos, cores.rc, rays, stubs, Hp);
   log('removed model assembled (' + ((Date.now() - t0) / 1000).toFixed(1) + ' s)');
   return { removed: M, haloPart: Hp, rc: cores.rc, plateau: cores.plateau, ref: hs.ref, halosShared: hs.halos, halos: halos, rays: rays, stubs: stubs };
}

// ---------------------------------------------------------------------------
// 8. Clean-up of the removed area (0.11; tried first in Python on the 0.10 output of the NGC 1760 masters).  Full
// removal takes the light out but leaves what the eye stops on under a screen stretch: the photon noise of the removed
// light (a grainier disc: 2.2 times the sky's noise at 80 px from the brightest Red star), dark blotches and streaks
// where the model took a little too much, and thin bright and dark lines along the arms from small errors in the
// spike's cross profile.  A blur of the area (1.5 to 6 px) leaves the streaks (5-15 px wide, not high frequency) and
// makes a smooth disc with an edge.  Three steps instead, each only where light was removed, the field stars and the
// cores protected:
//   1. even out the grain: where the removed light is above sigma, blend towards a 2 px blur (normalised, stars left
//      out) just enough to bring the local noise down to what the level left would have (the sky's in full removal);
//   2. lines along the spikes: the part of the residual coherent along each arm (running median along it, 2 fwhm either
//      side, field stars left out) smoothed across the arm (Gaussian, 1 fwhm): bright ridges and dark troughs merge into
//      their mean and the grain is not touched; only where spike light was removed (in full from 0.5 sigma on the arm's
//      centre line), along the arm's corridor (3 fwhm either side);
//   3. fill the dark: where the 2 px local mean of (output - sky - light kept) is below -1.5 sd of its own noise, it is
//      raised to that level, never by more than was removed there: it only adds light.
// The corrections of steps 2 and 3 are smooth background terms: estimated without the protected stars, applied under
// them too (else a protected star sits on an unlifted patch).  Field stars: matched filter (Gaussian of the seeing on
// the image minus its 2 fwhm median) above 5 times its spread in 8 px rings off the arms, separate, round (elongation
// <= 2.5) and peaked; dilated by one fwhm.  The medians run on a grid (4 px for the noise, 3 px for the background)
// and are interpolated: a median filter at every pixel is too slow for the boxes of the brightest stars.
// Brightest star of the Red, SII and H-alpha masters, in Node: pixels 1.6-6 r_c out whose 5 px mean is below -1 sigma
// 8.7 / 5.3 / 2.2 % -> 0.2 / 0 / 0 %; noise 60 px out 3.0 / 2.8 / 2.3 -> 1.12 / 1.07 / 1.04 times the sky's; lines
// along the arms (rms across the arm of 32 px means along it, 1.6-6 r_c) 0.86 / 0.70 / 0.58 -> 0.37 / 0.20 / 0.19
// sigma; 3.3 / 2.1 / 1.1 s.  The Python version gives the same (99 % of the pixels within 0.1 sigma) except at the
// edge of the cores, which it dimmed by 9-11 % at 1.1-1.2 r_c and brightened by 24-43 % at 1.35-1.6 r_c (a ring); here
// within 1 and 3 % (see DS_cleanStar).
// ---------------------------------------------------------------------------
var DS_CLEAN = { evenSd: 2.0, fillSd: 2.0, fillK: 1.5, across: 1.0, alongHalf: 2.0, alongSd: 3.0, corridor: 3.0, level: 0.5, protK: 5, noiseGrid: 4, bgGrid: 3 };
// Gaussian kernel as scipy.ndimage builds it (radius floor(4 sd + 0.5)), normalised.
function DS_gaussKernel(sd) {
   var R = Math.floor(4 * sd + 0.5), k = new Float64Array(2 * R + 1), s = 0, i;
   for (i = -R; i <= R; i++) { k[i + R] = Math.exp(-0.5 * i * i / (sd * sd)); s += k[i + R]; }
   for (i = 0; i < k.length; i++) k[i] /= s;
   return k;
}
// Gaussian filter of a w x h image, edges reflected (scipy.ndimage.gaussian_filter, mode 'reflect'); a new Float64Array.
function DS_gaussFilter(src, w, h, sd) {
   var k = DS_gaussKernel(sd), R = (k.length - 1) >> 1, L = k.length, tmp = new Float64Array(w * h), out = new Float64Array(w * h);
   var ext = new Float64Array(w + 2 * R), acc = new Float64Array(w), rows = new Int32Array(L), x, y, j;
   for (y = 0; y < h; y++) {
      var o = y * w;
      for (x = -R; x < w + R; x++) ext[x + R] = src[o + DS_reflectIdx(x, w)];
      for (x = 0; x < w; x++) { var s = 0; for (j = 0; j < L; j++) s += k[j] * ext[x + j]; tmp[o + x] = s; }
   }
   for (y = 0; y < h; y++) {
      for (j = 0; j < L; j++) rows[j] = DS_reflectIdx(y + j - R, h) * w;
      for (x = 0; x < w; x++) acc[x] = 0;
      for (j = 0; j < L; j++) { var kj = k[j], rr = rows[j]; for (x = 0; x < w; x++) acc[x] += kj * tmp[rr + x]; }
      var oo = y * w;
      for (x = 0; x < w; x++) out[oo + x] = acc[x];
   }
   return out;
}
// 1-D Gaussian of an array, edges reflected (scipy gaussian_filter1d, mode 'reflect').
function DS_gauss1Reflect(a, sd) {
   var k = DS_gaussKernel(sd), R = (k.length - 1) >> 1, n = a.length, out = new Float64Array(n), i, j;
   for (i = 0; i < n; i++) { var s = 0; for (j = -R; j <= R; j++) s += k[j + R] * a[DS_reflectIdx(i + j, n)]; out[i] = s; }
   return out;
}
// Normalised Gaussian: G(img wts) / G(wts) where G(wts) > 1e-3, else img.
function DS_nblur(img, wts, w, h, sd) {
   var N = w * h, p = new Float64Array(N), i;
   for (i = 0; i < N; i++) p[i] = img[i] * wts[i];
   var num = DS_gaussFilter(p, w, h, sd), den = DS_gaussFilter(wts, w, h, sd);
   for (i = 0; i < N; i++) num[i] = den[i] > 1e-3 ? num[i] / den[i] : img[i];
   return num;
}
// The same on an f-times coarser grid (block sums), bilinearly interpolated back: for wide, smooth blurs.
function DS_nblurCoarse(img, wts, w, h, sd, f) {
   var cw = Math.ceil(w / f), ch = Math.ceil(h / f), num = new Float64Array(cw * ch), den = new Float64Array(cw * ch), x, y, i;
   for (y = 0; y < h; y++) for (x = 0; x < w; x++) {
      var c = Math.floor(y / f) * cw + Math.floor(x / f), p = y * w + x;
      num[c] += img[p] * wts[p]; den[c] += wts[p];
   }
   var gn = DS_gaussFilter(num, cw, ch, sd / f), gd = DS_gaussFilter(den, cw, ch, sd / f), out = new Float64Array(w * h), q = new Float64Array(cw * ch);
   for (i = 0; i < cw * ch; i++) q[i] = gd[i] > 1e-3 * f * f ? gn[i] / gd[i] : NaN;
   for (y = 0; y < h; y++) {
      var fy = (y - 0.5 * (f - 1)) / f, iy = DS_clip(Math.floor(fy), 0, Math.max(ch - 2, 0)), ty = ch > 1 ? DS_clip(fy - iy, 0, 1) : 0;
      for (x = 0; x < w; x++) {
         var fx = (x - 0.5 * (f - 1)) / f, ix = DS_clip(Math.floor(fx), 0, Math.max(cw - 2, 0)), tx = cw > 1 ? DS_clip(fx - ix, 0, 1) : 0;
         var a = iy * cw + ix, b = cw > 1 ? a + 1 : a, c2 = ch > 1 ? a + cw : a, d = ch > 1 ? b + cw : b;
         var v = (1 - ty) * ((1 - tx) * q[a] + tx * q[b]) + ty * ((1 - tx) * q[c2] + tx * q[d]);
         out[y * w + x] = v === v ? v : img[y * w + x];
      }
   }
   return out;
}
// Median of a[0..n) as numpy; a is reordered.
function DS_medianInPlace(a, n) { return DS_median(a, 0, n, a); }
// 1.4826 x the median absolute deviation of a[0..n) (a is overwritten).
function DS_rmadInPlace(a, n) {
   if (n <= 0) return NaN;
   var m = DS_medianInPlace(a, n), i;
   for (i = 0; i < n; i++) a[i] = Math.abs(a[i] - m);
   return 1.4826 * DS_medianInPlace(a, n);
}
// Median over the (2 hw + 1)^2 window (cut at the edges) on a grid of step g, bilinearly interpolated between the nodes.
function DS_gridMedian(src, w, h, hw, g) {
   var nx = Math.ceil((w - 1) / g) + 1, ny = Math.ceil((h - 1) / g) + 1, grid = new Float64Array(nx * ny), buf = new Float64Array((2 * hw + 1) * (2 * hw + 1));
   var xs = new Float64Array(nx), ys = new Float64Array(ny), gx, gy, x, y;
   for (gx = 0; gx < nx; gx++) xs[gx] = Math.min(gx * g, w - 1);
   for (gy = 0; gy < ny; gy++) ys[gy] = Math.min(gy * g, h - 1);
   for (gy = 0; gy < ny; gy++) {
      var ya = Math.max(0, ys[gy] - hw), yb = Math.min(h - 1, ys[gy] + hw);
      for (gx = 0; gx < nx; gx++) {
         var xa = Math.max(0, xs[gx] - hw), xb = Math.min(w - 1, xs[gx] + hw), n = 0;
         for (y = ya; y <= yb; y++) { var o = y * w; for (x = xa; x <= xb; x++) buf[n++] = src[o + x]; }
         grid[gy * nx + gx] = DS_medianInPlace(buf, n);
      }
   }
   var out = new Float64Array(w * h), ixs = new Int32Array(w), txs = new Float64Array(w);
   for (x = 0; x < w; x++) {
      var i0 = nx > 1 ? Math.min(Math.floor(x / g), nx - 2) : 0;
      ixs[x] = i0; txs[x] = nx > 1 ? (x - xs[i0]) / (xs[i0 + 1] - xs[i0]) : 0;
   }
   for (y = 0; y < h; y++) {
      var j0 = ny > 1 ? Math.min(Math.floor(y / g), ny - 2) : 0, ty = ny > 1 ? (y - ys[j0]) / (ys[j0 + 1] - ys[j0]) : 0, r0 = j0 * nx, r1 = ny > 1 ? r0 + nx : r0;
      for (x = 0; x < w; x++) {
         var a = ixs[x], tx = txs[x], b = nx > 1 ? a + 1 : a;
         out[y * w + x] = (1 - ty) * ((1 - tx) * grid[r0 + a] + tx * grid[r0 + b]) + ty * ((1 - tx) * grid[r1 + a] + tx * grid[r1 + b]);
      }
   }
   return out;
}
// Normalised Gaussian along one axis (0: along the rows index i of v[i * nt + j]) over the finite values (zero outside,
// as scipy gaussian_filter1d mode 'constant' on the values and on the finite mask); NaN where the weight is under 0.05.
function DS_ngauss1(v, nr, nt, sd, axis) {
   var k = DS_gaussKernel(sd), R = (k.length - 1) >> 1, out = new Float64Array(nr * nt), i, j, q;
   var len = axis === 0 ? nr : nt, stride = axis === 0 ? nt : 1, lines = axis === 0 ? nt : nr, lstride = axis === 0 ? 1 : nt;
   for (q = 0; q < lines; q++) {
      var base = q * lstride;
      for (i = 0; i < len; i++) {
         var s = 0, d = 0, j0 = Math.max(-R, -i), j1 = Math.min(R, len - 1 - i);
         for (j = j0; j <= j1; j++) { var val = v[base + (i + j) * stride]; if (val === val) { s += k[j + R] * val; d += k[j + R]; } }
         out[base + i * stride] = d > 0.05 ? s / d : NaN;
      }
   }
   return out;
}
// Connected components of a 0/1 mask, 4-connected (scipy.ndimage.label default).  Returns {lab (Int32Array), n}.
function DS_components(mask, w, h) {
   var N = w * h, lab = new Int32Array(N), stack = new Int32Array(N), n = 0, i;
   for (i = 0; i < N; i++) {
      if (!mask[i] || lab[i]) continue;
      n++; var sp = 0; stack[sp++] = i; lab[i] = n;
      while (sp > 0) {
         var p = stack[--sp], x = p % w;
         if (x > 0 && mask[p - 1] && !lab[p - 1]) { lab[p - 1] = n; stack[sp++] = p - 1; }
         if (x < w - 1 && mask[p + 1] && !lab[p + 1]) { lab[p + 1] = n; stack[sp++] = p + 1; }
         if (p >= w && mask[p - w] && !lab[p - w]) { lab[p - w] = n; stack[sp++] = p - w; }
         if (p + w < N && mask[p + w] && !lab[p + w]) { lab[p + w] = n; stack[sp++] = p + w; }
      }
   }
   return { lab: lab, n: n };
}
// Sky of a star's box: a plane through the sky modes of 16 sectors of the ring r0 <= r < r1 off the arms (3 sigma clipped
// eight times, then mode = 2.5 median - 1.5 mean: the median of a crowded star field sits above its sky); sectors with
// fewer than 30 pixels are skipped; a constant from the whole ring with fewer than 3 sectors; fallback the given level.
// v: the box values (output - light kept).  Returns {c0, c1, c2}: sky = c0 + c1 dx + c2 dy.
function DS_cleanSky(v, r, off, w, h, cx, cy, r0, r1, fallback) {
   function mode(a) {
      var n = a.length, it, i, s = new Float64Array(n);
      for (i = 0; i < n; i++) s[i] = a[i];
      for (it = 0; it < 8 && n > 0; it++) {
         var t = new Float64Array(n);
         for (i = 0; i < n; i++) t[i] = s[i];
         var m = DS_medianInPlace(t, n);
         for (i = 0; i < n; i++) t[i] = Math.abs(s[i] - m);
         var sd = 1.4826 * DS_medianInPlace(t, n), k = 0;
         for (i = 0; i < n; i++) if (Math.abs(s[i] - m) < 3 * sd) s[k++] = s[i];
         n = k;
      }
      if (n === 0) return NaN;
      var mean = 0, t2 = new Float64Array(n);
      for (i = 0; i < n; i++) { mean += s[i]; t2[i] = s[i]; }
      return 2.5 * DS_medianInPlace(t2, n) - 1.5 * mean / n;
   }
   var sec = [], all = [], sx = [], sy = [], q, x, y;
   for (q = 0; q < 16; q++) { sec.push([]); sx.push(0); sy.push(0); }
   for (y = 0; y < h; y++) for (x = 0; x < w; x++) {
      var i = y * w + x;
      if (!off[i] || r[i] < r0 || r[i] >= r1) continue;
      var dx = x - cx, dy = y - cy, k2 = Math.floor((Math.atan2(dy, dx) + Math.PI) / (2 * Math.PI) * 16);
      if (k2 < 0 || k2 > 15) continue;
      sec[k2].push(v[i]); sx[k2] += dx; sy[k2] += dy; all.push(v[i]);
   }
   var rows = [];
   for (q = 0; q < 16; q++) if (sec[q].length > 30) rows.push([mode(sec[q]), sx[q] / sec[q].length, sy[q] / sec[q].length]);
   if (rows.length >= 3) {
      var N9 = new Float64Array(9), rh = new Float64Array(3), a1, a2;
      for (q = 0; q < rows.length; q++) { var d3 = [1, rows[q][1], rows[q][2]]; for (a1 = 0; a1 < 3; a1++) { rh[a1] += d3[a1] * rows[q][0]; for (a2 = 0; a2 < 3; a2++) N9[a1 * 3 + a2] += d3[a1] * d3[a2]; } }
      try { var c = DS_solveSPD(N9, 3, rh); if (c[0] === c[0]) return { c0: c[0], c1: c[1], c2: c[2] }; } catch (e) {}
   }
   var mm = all.length > 30 ? mode(all) : NaN;
   return { c0: mm === mm ? mm : fallback, c1: 0, c2: 0 };
}
// Extent of what star k's removal left to clean: Rd = outermost 10 px ring whose removed light off the arms averages
// above 0.25 sigma, Ra = outermost 10 px of the arms' centre lines above 0.5 sigma (the brightest arm).  The box: half
// Hc = max(Hs, Ra + 2 fwhm) with Hs = max(1.25 Rd, 8 r_c) (its sky ring 0.85-1 Hs, its far ring 0.75-0.95 Hs).
function DS_cleanExtent(ctx, k) {
   var s = ctx.stars[k], rc = ctx.rc[k], sig = ctx.sig, fw = ctx.fw, W = ctx.W, H = ctx.H, Rs = Math.max(s.Rp || 0, s.R || 0, 10 * rc);
   var na = ctx.angles.length, cu = [], su = [], g, q, x, y, sd, rho;
   for (g = 0; g < na; g++) { cu.push(Math.cos(ctx.angles[g] * Math.PI / 180)); su.push(Math.sin(ctx.angles[g] * Math.PI / 180)); }
   var b = DS_rectAround(s.cx, s.cy, Rs, W, H, true), nb = Math.floor(Rs / 10) + 1, sum = new Float64Array(nb), cnt = new Float64Array(nb);
   for (y = b.y0; y < b.y1; y += 2) for (x = b.x0; x < b.x1; x += 2) {
      var dx = x - s.cx, dy = y - s.cy, r = Math.sqrt(dx * dx + dy * dy), lat = 1e300;
      if (r >= Rs) continue;
      for (g = 0; g < na; g++) lat = Math.min(lat, Math.abs(-dx * su[g] + dy * cu[g]));
      if (lat <= Math.max(3 * fw, 0.035 * r)) continue;
      q = Math.floor(r / 10); sum[q] += ctx.rem[y * W + x]; cnt[q]++;
   }
   var Rd = 0, Ra = 0;
   for (q = 0; q < nb; q++) if (cnt[q] >= 20 && sum[q] / cnt[q] > 0.25 * sig) Rd = 10 * q + 5;
   for (q = 0; q < nb; q++) {
      var best = 0;
      for (g = 0; g < na; g++) for (sd = -1; sd <= 1; sd += 2) {
         var acc = 0, m = 0;
         for (rho = 10 * q; rho < 10 * q + 10; rho++) {
            var xi = Math.round(s.cx + sd * rho * cu[g]), yi = Math.round(s.cy + sd * rho * su[g]);
            if (xi < 0 || yi < 0 || xi >= W || yi >= H) continue;
            acc += ctx.rem[yi * W + xi]; m++;
         }
         if (m && acc / m > best) best = acc / m;
      }
      if (best > 0.5 * sig) Ra = 10 * q + 5;
   }
   var Hs = Math.max(1.25 * Rd, 8 * rc);
   return { Rd: Rd, Ra: Ra, Hs: Hs, Hc: Math.max(Hs, Ra + 2 * fw) };
}
// Step 2 on a box: for each spike direction, a strip along it through the star (rho along, t across, 1 px steps) of the
// residual res (stars, core and outside the box: missing); P = running median along rho (2 h + 1 samples) then a
// Gaussian along rho; Q = P smoothed across; D = (Q - P) times the spike light removed on the centre line (full from
// 'level' sigma); added back onto the corridor's pixels (|t| <= Wc, feathered over one fwhm) with weight aw.  Returns
// the light moved (sum of |change| / 2).
function DS_cleanLines(res, wts, aw, Sp, w, h, cx, cy, angles, fw, rc, sig, Hc, o) {
   var C = DS_CLEAN, sx = C.across * fw, hh = Math.round(C.alongHalf * fw), Wc = C.corridor * fw, Tm = Math.ceil(Wc + fw + 3 * sx), Rm = Math.ceil(1.42 * Hc);
   var nr = 2 * Rm + 1, nt = 2 * Tm + 1, img = { data: res, w: w, h: h, x0: 0, y0: 0 }, imw = { data: wts, w: w, h: h, x0: 0, y0: 0 }, ims = { data: Sp, w: w, h: h, x0: 0, y0: 0 };
   var v = new Float64Array(nr * nt), P0 = new Float64Array(nr * nt), ssl = new Float64Array(nr), win = new Float64Array(2 * hh + 1), moved = 0, g, i, j, q, x, y;
   for (g = 0; g < angles.length; g++) {
      var u = angles[g] * Math.PI / 180, cu = Math.cos(u), su = Math.sin(u);
      for (i = 0; i < nr; i++) {
         var rho = i - Rm, lmax = 0, inner = Math.abs(rho) < 1.3 * rc;
         for (j = 0; j < nt; j++) {
            var t = j - Tm, X = cx + rho * cu - t * su, Y = cy + rho * su + t * cu, sr = DS_bilinear(img, X, Y), sw = DS_bilinear(imw, X, Y);
            v[i * nt + j] = (!inner && sr === sr && sw > 0.5) ? sr : NaN;
            if (Math.abs(t) <= fw) { var sv = DS_bilinear(ims, X, Y); if (sv > lmax) lmax = sv; }
         }
         ssl[i] = lmax;
      }
      for (j = 0; j < nt; j++) for (i = 0; i < nr; i++) {
         var m = 0, a0 = Math.max(0, i - hh), a1 = Math.min(nr - 1, i + hh);
         for (q = a0; q <= a1; q++) { var vv = v[q * nt + j]; if (vv === vv) win[m++] = vv; }
         P0[i * nt + j] = m ? DS_medianInPlace(win, m) : NaN;
      }
      var P = DS_ngauss1(P0, nr, nt, C.alongSd, 0), Q = DS_ngauss1(P, nr, nt, sx, 1), lv = DS_gauss1Reflect(ssl, 4.0), D = new Float64Array(nr * nt);
      for (i = 0; i < nr; i++) {
         var wl = DS_clip(lv[i] / (C.level * sig), 0, 1);
         for (j = 0; j < nt; j++) { var pq = P[i * nt + j], qq = Q[i * nt + j]; D[i * nt + j] = (pq === pq && qq === qq) ? (qq - pq) * wl : 0; }
      }
      for (y = 0; y < h; y++) for (x = 0; x < w; x++) {
         var dx = x - cx, dy = y - cy, rr = dx * cu + dy * su, tt = -dx * su + dy * cu;
         if (Math.abs(tt) > Wc + fw || Math.abs(rr) > Rm) continue;
         var fi = rr + Rm, fj = tt + Tm, i0 = Math.min(Math.floor(fi), nr - 2), j0 = Math.min(Math.floor(fj), nt - 2), a = fi - i0, c = fj - j0;
         var d = (1 - a) * ((1 - c) * D[i0 * nt + j0] + c * D[i0 * nt + j0 + 1]) + a * ((1 - c) * D[(i0 + 1) * nt + j0] + c * D[(i0 + 1) * nt + j0 + 1]);
         var add = DS_clip((Wc + fw - Math.abs(tt)) / fw, 0, 1) * aw[y * w + x] * d;
         o[y * w + x] += add; moved += Math.abs(add);
      }
   }
   return moved / 2;
}
// Local noise of a w x h image: 1.4826 / sqrt 2 times the median of |first differences along x| over 15 x 15 px (on a
// grid of step g), and n0, its median over the pixels where far is set.  Returns {nl (Float64Array), n0}.
function DS_cleanNoise(src, far, w, h, g) {
   var N = w * h, tmp = new Float64Array(N), x, y, i, n = 0;
   for (y = 0; y < h; y++) { var oy = y * w; for (x = 0; x < w - 1; x++) tmp[oy + x] = Math.abs(src[oy + x + 1] - src[oy + x]); tmp[oy + w - 1] = tmp[oy + w - 2]; }
   var nl = DS_gridMedian(tmp, w, h, 7, g);
   for (i = 0; i < N; i++) { nl[i] *= 1.4826 / Math.SQRT2; if (far[i]) tmp[n++] = nl[i]; }
   return { nl: nl, n0: DS_medianInPlace(tmp, n) };
}
// The three steps on star k's box.  ctx: {A, W, H, out, rem (what was removed), spike (its spike part), kept (light the
// removal settings keep, or null), sig, bg, fw, angles, stars [{cx, cy, R, Rp}], rc [], q (core taper exponent, 10)}.
// Writes out and rem (out = A - rem) where the box changed.  Returns a summary, null when the box is too small or has no
// sky reference.  The light kept is set aside first: the steps work on the rest (sky, noise, field stars, what the
// model got wrong), so that the slope of a kept halo neither reads as noise nor sits under the blur; its photon noise
// sets the grain step 1 aims at.  Light kept: what the settings keep, and the part of the model the core taper keeps
// (DS_assemble: removed = model (1 - G), G = (r / r_c)^-q of the nearest fitted core, so model G = (removed + kept)
// G / (1 - G)).  Left in, the steep wing of a core read as grain, and the blur next to the protected core pulled it
// down: by up to 60 sigma (16 %) at 1.2 r_c on the brightest Red star, a ring at the edge of the core.  The field stars
// are still found on the output as it is (as in the Python version): set aside, the core wing no longer raised the
// threshold near the core, and a residual dash of the PSF beside an arm was taken for a star and kept grainy.
function DS_cleanStar(ctx, k) {
   var C = DS_CLEAN, W = ctx.W, sig = ctx.sig, fw = ctx.fw, s = ctx.stars[k], rc = ctx.rc[k], ext = DS_cleanExtent(ctx, k), Hs = ext.Hs, Hc = ext.Hc;
   var b = DS_rectAround(s.cx, s.cy, Hc, W, ctx.H, true), w = b.x1 - b.x0, h = b.y1 - b.y0, N = w * h, i, j, x, y, g, q, n;
   if (w < 32 || h < 32) return null;
   var cxb = s.cx - b.x0, cyb = s.cy - b.y0, na = ctx.angles.length, cu = [], su = [];
   for (g = 0; g < na; g++) { cu.push(Math.cos(ctx.angles[g] * Math.PI / 180)); su.push(Math.sin(ctx.angles[g] * Math.PI / 180)); }
   var o = new Float64Array(N), o0 = new Float32Array(N), R = new Float64Array(N), Sp = new Float64Array(N), K = ctx.kept ? new Float64Array(N) : null;
   var r = new Float64Array(N), off = new Uint8Array(N), rmax = 0;
   for (y = 0; y < h; y++) for (x = 0; x < w; x++) {
      i = y * w + x; j = (b.y0 + y) * W + b.x0 + x;
      o[i] = o0[i] = ctx.out[j]; R[i] = ctx.rem[j]; Sp[i] = ctx.spike[j]; if (K) K[i] = ctx.kept[j];
      var dx = x - cxb, dy = y - cyb, rr = Math.sqrt(dx * dx + dy * dy), lat = 1e300;
      for (g = 0; g < na; g++) lat = Math.min(lat, Math.abs(-dx * su[g] + dy * cu[g]));
      r[i] = rr; off[i] = lat > Math.max(3 * fw, 0.035 * rr) ? 1 : 0; if (rr > rmax) rmax = rr;
   }
   var qx = ctx.q || 10, Gm = new Float64Array(N);
   for (q = 0; q < ctx.stars.length; q++) {   // G of every fitted core near the box ((r / r_c)^-10 is under 1e-6 beyond 4 r_c)
      var xg = ctx.stars[q].cx - b.x0, yg = ctx.stars[q].cy - b.y0, cg = ctx.rc[q], eg = 4 * cg;
      if (xg < -eg || yg < -eg || xg > w + eg || yg > h + eg) continue;
      for (y = Math.max(0, Math.floor(yg - eg)); y <= Math.min(h - 1, Math.ceil(yg + eg)); y++) for (x = Math.max(0, Math.floor(xg - eg)); x <= Math.min(w - 1, Math.ceil(xg + eg)); x++) {
         var rg = Math.sqrt((x - xg) * (x - xg) + (y - yg) * (y - yg)), gg = rg < cg ? 1 : Math.pow(rg / cg, -qx);
         if (gg > Gm[y * w + x]) Gm[y * w + x] = gg;
      }
   }
   for (i = 0; i < N; i++) if (Gm[i] > 0 && Gm[i] < 0.999) { if (!K) K = new Float64Array(N); K[i] += (R[i] + K[i]) * Gm[i] / (1 - Gm[i]); }
   Gm = null;
   if (K) for (i = 0; i < N; i++) o[i] -= K[i];
   // sky plane, the far ring (noise references)
   var sky = DS_cleanSky(o, r, off, w, h, cxb, cyb, 0.85 * Hs, Hs, ctx.bg);
   var far = new Uint8Array(N), nfar = 0;
   for (i = 0; i < N; i++) if (off[i] && r[i] > 0.75 * Hs && r[i] < 0.95 * Hs) { far[i] = 1; nfar++; }
   if (nfar < 200) { nfar = 0; for (i = 0; i < N; i++) { far[i] = (off[i] && r[i] > 2 * rc && R[i] < 0.1 * sig) ? 1 : 0; nfar += far[i]; } }
   if (nfar < 200) return null;
   var tmp = new Float64Array(N);
   // local noise relative to the far ring's: of the rest (nr, for the steps) and of the output as it is (for the stars)
   var nz = DS_cleanNoise(o, far, w, h, C.noiseGrid), nd = K ? DS_cleanNoise(o0, far, w, h, C.noiseGrid) : nz, nl = nd.nl, nr = new Float64Array(N), nrd = new Float64Array(N);
   for (i = 0; i < N; i++) { nr[i] = nz.nl[i] / nz.n0; nrd[i] = nl[i] / nd.n0; }
   nz = null;
   // field stars: matched filter of the output minus its median over (int(2 fwhm) | 1)^2 px
   var bgm = DS_gridMedian(o0, w, h, (Math.floor(2 * fw) | 1) >> 1, C.bgGrid);
   for (i = 0; i < N; i++) bgm[i] = o0[i] - bgm[i];
   var sm = DS_gaussFilter(bgm, w, h, fw / 2.355);
   bgm = null;
   var nrg = Math.floor(rmax / 8) + 1, cnt = new Int32Array(nrg + 1);
   for (i = 0; i < N; i++) if (off[i]) cnt[Math.floor(r[i] / 8) + 1]++;
   for (q = 0; q < nrg; q++) cnt[q + 1] += cnt[q];
   var pos = new Int32Array(cnt), vals = new Float64Array(Math.max(cnt[nrg], 1)), mids = [], prof = [];
   for (i = 0; i < N; i++) if (off[i]) vals[pos[Math.floor(r[i] / 8)]++] = sm[i];
   for (q = 0; q < nrg; q++) {
      var nq = cnt[q + 1] - cnt[q];
      if (nq > 50) { var seg = new Float64Array(nq); for (i = 0; i < nq; i++) seg[i] = vals[cnt[q] + i]; mids.push(8 * q + 4); prof.push(DS_rmadInPlace(seg, nq)); }
   }
   vals = null; pos = null;
   for (i = 0, n = 0; i < N; i++) if (far[i]) tmp[n++] = sm[i];
   var sfar = DS_rmadInPlace(tmp, n), det = new Uint8Array(N);
   for (i = 0; i < N; i++) {
      var th = sfar * nrd[i];
      if (mids.length) th = Math.max(th, DS_interp1(mids, prof, r[i]));
      det[i] = sm[i] > C.protK * th ? 1 : 0;
   }
   // keep separate, round, peaked detections: not the spike roots and core wings attached to the core, not line-like
   // pieces of spike (elongation > 2.5), not smooth blobs of residual (a star falls from its centre to 1-1.5 fwhm by far
   // more than from there to 2-3 fwhm; a blob twice as wide does not)
   var cc = DS_components(det, w, h), nc = cc.n, lab = cc.lab, cn = new Float64Array(nc + 1), Sx = new Float64Array(nc + 1), Sy = new Float64Array(nc + 1);
   var Sxx = new Float64Array(nc + 1), Syy = new Float64Array(nc + 1), Sxy = new Float64Array(nc + 1), rmin = new Float64Array(nc + 1), pv = new Float64Array(nc + 1), pk = new Int32Array(nc + 1);
   for (q = 0; q <= nc; q++) { rmin[q] = Infinity; pv[q] = -Infinity; pk[q] = -1; }
   for (i = 0; i < N; i++) {
      var L = lab[i];
      if (!L) continue;
      x = i % w; y = (i - x) / w;
      cn[L]++; Sx[L] += x; Sy[L] += y; Sxx[L] += x * x; Syy[L] += y * y; Sxy[L] += x * y;
      if (r[i] < rmin[L]) rmin[L] = r[i];
      if (sm[i] > pv[L]) { pv[L] = sm[i]; pk[L] = i; }
   }
   var keep = new Uint8Array(nc + 1), R3 = Math.floor(3 * fw) + 1, nkept = 0, ring1 = [], ring2 = [];
   for (q = 1; q <= nc; q++) {
      if (rmin[q] < 1.8 * rc) continue;
      var mq = cn[q];
      if (mq >= 5) {
         var mx = Sx[q] / mq, my = Sy[q] / mq, va = (Syy[q] - mq * my * my) / (mq - 1) + 0.25, vc = (Sxx[q] - mq * mx * mx) / (mq - 1) + 0.25, vb = (Sxy[q] - mq * mx * my) / (mq - 1);
         var tr = 0.5 * (va + vc), dd = Math.sqrt(0.25 * (va - vc) * (va - vc) + vb * vb);
         if (Math.sqrt((tr + dd) / (tr - dd)) > 2.5) continue;
      }
      var px = pk[q] % w, py = (pk[q] - px) / w;
      if (py - R3 >= 0 && px - R3 >= 0 && py + R3 < h && px + R3 < w) {
         var c0 = 0, n0 = 0, n1 = 0, n2 = 0, ox, oy2;
         ring1.length = 0; ring2.length = 0;
         for (oy2 = -R3; oy2 <= R3; oy2++) for (ox = -R3; ox <= R3; ox++) {
            var qq = Math.sqrt(ox * ox + oy2 * oy2) / fw, val = o0[(py + oy2) * w + px + ox];
            if (qq < 0.5) { c0 += val; n0++; }
            else if (qq >= 1 && qq < 1.5) ring1.push(val);
            else if (qq >= 2 && qq < 3) ring2.push(val);
         }
         c0 /= n0; n1 = ring1.length; n2 = ring2.length;
         var c1 = DS_arrMedian(ring1), c2 = DS_arrMedian(ring2);
         if ((c0 - c1) < 3 * Math.max(c1 - c2, 0) && (c0 - c1) < 20 * nl[pk[q]] / 0.6745) continue;
      }
      keep[q] = 1; nkept++;
   }
   var dm = new Float64Array(N), rd = Math.round(fw), r2 = rd * rd, ox2, oy3;
   for (i = 0; i < N; i++) {
      if (!lab[i] || !keep[lab[i]]) continue;
      x = i % w; y = (i - x) / w;
      for (oy3 = -rd; oy3 <= rd; oy3++) {
         var yy = y + oy3;
         if (yy < 0 || yy >= h) continue;
         for (ox2 = -rd; ox2 <= rd; ox2++) { var xx = x + ox2; if (ox2 * ox2 + oy3 * oy3 <= r2 && xx >= 0 && xx < w) dm[yy * w + xx] = 1; }
      }
   }
   lab = null; det = null; sm = null; nl = null; nrd = null; nd = null; r = null; off = null;
   var ps = DS_gaussFilter(dm, w, h, 1.5), pc = new Float64Array(N);
   dm = null;
   for (q = 0; q < ctx.stars.length; q++) {   // the protected cores of every fitted star in the box: untouched inside 1.1 r_c
      var xq = ctx.stars[q].cx - b.x0, yq = ctx.stars[q].cy - b.y0, cq = ctx.rc[q], e = 1.3 * cq;
      if (xq < -e || yq < -e || xq > w + e || yq > h + e) continue;
      for (y = Math.max(0, Math.floor(yq - e)); y <= Math.min(h - 1, Math.ceil(yq + e)); y++) for (x = Math.max(0, Math.floor(xq - e)); x <= Math.min(w - 1, Math.ceil(xq + e)); x++) {
         var vq = DS_clip((e - Math.sqrt((x - xq) * (x - xq) + (y - yq) * (y - yq))) / (0.2 * cq), 0, 1);
         if (vq > pc[y * w + x]) pc[y * w + x] = vq;
      }
   }
   var wts = new Float64Array(N), aw = new Float64Array(N);
   for (i = 0; i < N; i++) { ps[i] = DS_clip(2 * ps[i], 0, 1); wts[i] = 1 - Math.max(ps[i], pc[i]); aw[i] = 1 - pc[i]; if (ps[i] >= 0.01) far[i] = 0; }
   ps = null; pc = null;
   // 1. even out the grain
   var bl = DS_nblur(o, wts, w, h, C.evenSd), nev = 0;
   for (i = 0; i < N; i++) {
      var tgt = K ? Math.sqrt(1 + Math.max(K[i], 0) / ctx.bg) : 1, T = DS_clip((R[i] / sig - 1) / 2, 0, 1);
      if (T > 0 && wts[i] > 0 && nr[i] > tgt) { o[i] += wts[i] * T * (1 - tgt / nr[i]) * (bl[i] - o[i]); nev++; }
      nr[i] = Math.max(nr[i] - T * (nr[i] - tgt), tgt);
   }
   bl = null;
   // 2. lines along the spikes
   var res = new Float64Array(N);
   for (y = 0; y < h; y++) for (x = 0; x < w; x++) { i = y * w + x; res[i] = o[i] - (sky.c0 + sky.c1 * (x - cxb) + sky.c2 * (y - cyb)); }
   var moved = DS_cleanLines(res, wts, aw, Sp, w, h, cxb, cyb, ctx.angles, fw, rc, sig, Hc, o);
   // 3. fill the dark
   for (y = 0; y < h; y++) for (x = 0; x < w; x++) { i = y * w + x; res[i] = o[i] - (sky.c0 + sky.c1 * (x - cxb) + sky.c2 * (y - cyb)); }
   var Bm = DS_nblur(res, wts, w, h, C.fillSd);
   res = null;
   for (i = 0, n = 0; i < N; i++) if (far[i]) tmp[n++] = Bm[i];
   var sB = DS_rmadInPlace(tmp, n), cap = DS_gaussFilter(R, w, h, 1.5), F = new Float64Array(N), filled = 0;
   for (i = 0; i < N; i++) F[i] = Math.min(Math.max(0, -Bm[i] - C.fillK * sB * nr[i]), cap[i]);
   var Fu = DS_nblurCoarse(F, wts, w, h, 1.5 * fw, 4);
   for (i = 0; i < N; i++) { var ff = aw[i] * (wts[i] * F[i] + (1 - wts[i]) * Math.min(Fu[i], cap[i])); o[i] += ff; filled += ff; }
   // back into the image (the light kept with it): removed = A - output, output = A - removed (float32), where the box changed
   if (K) for (i = 0; i < N; i++) o[i] += K[i];
   var nchg = 0;
   for (y = 0; y < h; y++) for (x = 0; x < w; x++) {
      i = y * w + x;
      if (DS_f32(o[i]) === o0[i]) continue;
      j = (b.y0 + y) * W + b.x0 + x;
      ctx.rem[j] = ctx.A[j] - o[i]; ctx.out[j] = ctx.A[j] - ctx.rem[j]; nchg++;
   }
   return { k: k, box: b, w: w, h: h, Rd: ext.Rd, Ra: ext.Ra, sky: sky, stars: nkept, evened: nev, moved: moved / sig, filled: filled / sig, changed: nchg };
}
// Step 8 for every star, in the order of the fit (brightest first); each box sees the result of the previous ones.
function DS_cleanUp(ctx) {
   var log = ctx.log || function () {}, out = [], k;
   for (k = 0; k < ctx.stars.length; k++) {
      var t0 = Date.now(), res = DS_cleanStar(ctx, k);
      out.push(res);
      if (res) log('clean-up around star ' + (k + 1) + ': ' + res.w + ' x ' + res.h + ' px, ' + res.stars + ' field stars protected, grain evened on ' + res.evened +
                   ' px, ' + res.moved.toFixed(0) + ' sigma.px moved across the arms, ' + res.filled.toFixed(0) + ' sigma.px filled (' + ((Date.now() - t0) / 1000).toFixed(1) + ' s)');
      else log('clean-up around star ' + (k + 1) + ': skipped (box too small or no sky around it)');
      if (ctx.abort && ctx.abort()) throw new Error('aborted');
   }
   return out;
}

// ---------------------------------------------------------------------------
// 9. Saturated cores rebuilt (0.12; an option, off by default; tried first in Python on the 0.11 output of the red
// NGC 1760 master).  Despike keeps a fitted star's core untouched inside its protected radius r_c and, outside it, the
// part of the model the core taper leaves (G = (r / r_c)^-q).  A saturated star is then a flat plateau with its own
// unclipped wing around it and, where the taper ends, a sharp edge: a "fried egg" (the brightest Red star is white to
// 31 px under a screen stretch and gone by 46 px).  Rebuilding the saturated pixels alone changes nothing the eye sees:
// the edge is the problem.  This step replaces, around each fitted star with a saturated plateau, all that is left of
// the star, the protected core and the light the taper kept, by a synthetic star:
//    v = S' + sky + w (out - K - sky) + sqrt(1 - w^2) n      within 1.6 r_c,
//    v = out - K + S'                                        beyond,
// where S = F' p(|x - c|), a unit-flux radial profile p (the seeing Moffat of the image, a Gaussian of the same FWHM,
// or the profile of the image's own unsaturated stars, DS_empiricalPSF) times a flux F', centred on the centroid c of
// the plateau (up to 1.2 px from the spike crossing on the Red stars); S' is S with its top held at the plateau level
// (see the modes); K = (removed + kept) G / (1 - G), the light the taper kept (DS_assemble), from a copy taken before
// the clean-up changes the removed image (DS_coreKeep); w rises smoothly from 0 at 1.3 r_c to 1 at 1.6 r_c (the
// clean-up leaves the cores untouched to 1.1 r_c and blends to 1.3 r_c; a blend starting at r_c showed a ring); sky: a
// plane through the sky modes of 16 sectors of 2.5-4 r_c off the arms (DS_cleanSky); n: noise made like the cleaned
// output's in the ring 1.6-2.4 r_c (DS_coreNoise: the same sd and the same correlation of neighbouring pixels, both
// measured on the pixel minus its 7 x 7 median).  Two modes:
//    scientific: F' = F, the total flux measured from the spikes (on the Red master F times the seeing Moffat gives
//       every star's saturated radius within 0.6 px), and S' = min(S, top): the plateau stays flat at its level, every
//       pixel under it holds the measured flux;
//    aesthetic: the saturated stars' brightness compressed on a log scale, F' = F_s (F / F_s)^(1 - c), F_s = top / p(0)
//       being the flux whose peak just reaches the plateau level (the brightest star that does not saturate) and c the
//       compression (0.5: a star 100 times F_s is rebuilt 10 times F_s; 1: every one at F_s); the top rounded into a
//       dome: S unchanged up to half the plateau level, knee + a ln(1 + (S - knee) / a) above it, a such that the
//       centre reaches the plateau level (the slope stays continuous at the knee).
// F' is never under F_s (the plateau shows the peak reached the saturation level).  Nothing is written above the
// plateau level inside 1.3 r_c, nor above the image's maximum anywhere.  despiked = master - removed still holds: the
// light added shows in the removed image as negative values.  It needs the halos fully removed: a halo kept
// (attenuated, or a strength under 1) holds the star's own wing, which the synthetic star would double.  The field
// stars inside 1.3 r_c go with the rest (hidden in the core's glare before).
// ---------------------------------------------------------------------------
var DS_CORES = { blend0: 1.3, blend1: 1.6, ring0: 1.6, ring1: 2.4, sky0: 2.5, sky1: 4.0, keep: 3.0, knee: 0.5, plat: 0.97, flat: 0.98, nflat: 9, eps: 0.01, rmax: 400, seed: 12 };
// Whether step 9 runs: P.coreRebuild, with the halos fully removed.  Returns {on, why (when asked for but not run)}.
function DS_coresWanted(P) {
   if (!P.coreRebuild) return { on: false, why: '' };
   if (P.haloMode === 'attenuate' || (P.haloStrength !== undefined && P.haloStrength < 0.995))
      return { on: false, why: "the halos are not fully removed (attenuated, or a strength under 1): what is kept of them holds the star's own wing, which the rebuilt star would double" };
   return { on: true, why: '' };
}
// What the core taper kept, (removed + kept) G / (1 - G), needs removed as DS_compose leaves it: copies of removed +
// kept around each fitted star (half 3 r_c + 2 px; the taper leaves under 2e-5 of the model beyond 3 r_c), taken
// before the clean-up changes removed.  kept may be null.  Returns [{x0, y0, w, h, data (Float32Array)}].
function DS_coreKeep(rem, kept, W, H, stars, rc) {
   var out = [], k, x, y;
   for (k = 0; k < stars.length; k++) {
      var b = DS_rectAround(stars[k].cx, stars[k].cy, DS_CORES.keep * rc[k] + 2, W, H, true), w = Math.max(b.x1 - b.x0, 0), h = Math.max(b.y1 - b.y0, 0), d = new Float32Array(w * h);
      for (y = 0; y < h; y++) for (x = 0; x < w; x++) { var j = (b.y0 + y) * W + b.x0 + x; d[y * w + x] = rem[j] + (kept ? kept[j] : 0); }
      out.push({ x0: b.x0, y0: b.y0, w: w, h: h, data: d });
   }
   return out;
}
// Unit-flux radial profile of the rebuilt cores: 'moffat' (seeing FWHM fw, beta be), 'gaussian' (FWHM fw) or 'image'
// (emp from DS_empiricalPSF: linear between its samples, 0 beyond them).  Returns {kind, at(r), p0 (its maximum), rmax,
// fwhm}.
function DS_coreProfile(kind, fw, be, emp) {
   if (kind === 'image') {
      var st = emp.step, tab = emp.p, n = tab.length, mx = 0, i;
      for (i = 0; i < n; i++) if (tab[i] > mx) mx = tab[i];
      return { kind: 'image', p0: mx, rmax: (n - 1) * st, fwhm: emp.fwhm,
               at: function (r) { var u = r / st, j = Math.floor(u); return j >= n - 1 ? 0 : tab[j] + (u - j) * (tab[j + 1] - tab[j]); } };
   }
   if (kind === 'gaussian') {
      var s2 = fw * fw / (8 * Math.LN2), cg = 1 / (2 * Math.PI * s2);
      return { kind: 'gaussian', p0: cg, rmax: Infinity, fwhm: fw, at: function (r) { return cg * Math.exp(-r * r / (2 * s2)); } };
   }
   var a2 = fw * fw / (4 * (Math.pow(2, 1 / be) - 1)), cm = (be - 1) / (Math.PI * a2);
   return { kind: 'moffat', p0: cm, rmax: Infinity, fwhm: fw, beta: be, at: function (r) { return cm * Math.pow(1 + r * r / a2, -be); } };
}
// Radial profile of the image's own unsaturated stars, for the 'image' profile of the rebuilt cores (prototype
// ds12/emp_psf.py).  Candidates: the peaks DS_seeing takes (3 x 3 mean, the maximum of its 41 x 41 px, between sky + 300
// sigma and 30 % of the way to the image's maximum), the brightest first (their wings stand highest above the noise), at
// least 100 px from the edges and outside the discs to avoid (the fitted stars' halos).  For each: a Moffat fit on its
// 31 x 31 px core gives the sub-pixel centre (kept when the fit's rms is under 3 % of its amplitude, its FWHM within
// 0.7-1.5 times the seeing's, and no 3 x 3 mean of data - fit 4-14 px out above 5 % of the amplitude: no neighbour); its
// sky, a plane through the sky modes of 16 sectors of the ring 80-100 px (DS_cleanSky; a ring at 45-60 px still held
// enough of the wing to steepen it from r^-3.1 to r^-4 on the Red NGC 1760 master); its profile, the medians of 0.5 px
// rings (3 px or more each) off its own spikes (2 px either side, beyond 4 px) and, inside 3 px, its fit (rings there
// hold 0 to 3 px: their medians flattened the top and widened the FWHM from 6.65 to 7.07 px), divided by its integral
// within 30 px.  Then the median over up to 50 stars.  Its wing: c r^q fitted at 20-40 px, knowing that the sky ring
// took c <r^q> (r^q averaged over the ring) from every median (q on a 0.01 grid from -6 to -2.5, ln c the mean of the
// log residuals); that share given back to the medians, which are continued by c r^q (blended in over 25-35 px),
// tapered to 0 over the last 20 % of rmax and normalised to unit flux.  Returns {step (0.25 px), p (Float64Array),
// fwhm, tail (q), n (stars)}, or null with fewer than 10 stars or no wing to fit.  o: {bg, sig, max, fw (seeing FWHM),
// angles (deg), avoid: [{cx, cy, r}], nmax (50), rmax (400)}.
function DS_empiricalPSF(A, W, H, o) {
   var nmax = o.nmax || 50, rmax = o.rmax || DS_CORES.rmax, HW = 100, NB = 120, S0 = 80, S1 = 100, nn = 2 * HW + 1, bg = o.bg, sig = o.sig, avoid = o.avoid || [], g, i, j, b, x, y;
   var pk = DS_localMaxima(A, W, H, 3, 20, bg + 300 * sig, bg + 0.3 * (o.max - bg)), na = o.angles.length, cu = [], su = [];
   for (g = 0; g < na; g++) { cu.push(Math.cos(o.angles[g] * Math.PI / 180)); su.push(Math.sin(o.angles[g] * Math.PI / 180)); }
   var win = new Float64Array(nn * nn), rr = new Float64Array(nn * nn), all = new Uint8Array(nn * nn), vals = [], profs = [];
   for (i = 0; i < nn * nn; i++) all[i] = 1;
   for (b = 0; b < NB; b++) vals.push([]);
   for (i = 0; i < pk.length && profs.length < nmax; i++) {
      var px = pk[i].x, py = pk[i].y, skip = px < HW || py < HW || px >= W - HW || py >= H - HW;
      for (j = 0; j < avoid.length && !skip; j++) if ((px - avoid[j].cx) * (px - avoid[j].cx) + (py - avoid[j].cy) * (py - avoid[j].cy) < avoid[j].r * avoid[j].r) skip = true;
      if (skip) continue;
      var f = DS_moffatFit(A, W, H, px, py, 15, bg, 5 * sig);
      if (!f || !(f.rms < 0.03) || !(f.fwhm > 0.7 * o.fw && f.fwhm < 1.5 * o.fw)) continue;
      var amp = f.p[0], x0 = HW + f.p[1], y0 = HW + f.p[2], al2 = f.p[3] * f.p[3], bt = f.p[4], bk = f.p[5];
      for (y = 0; y < nn; y++) for (x = 0; x < nn; x++) {
         var dx = x - x0, dy = y - y0;
         win[y * nn + x] = A[(py - HW + y) * W + px - HW + x]; rr[y * nn + x] = Math.sqrt(dx * dx + dy * dy);
      }
      for (y = HW - 15; y <= HW + 15 && !skip; y++) for (x = HW - 15; x <= HW + 15 && !skip; x++) {
         if (rr[y * nn + x] < 4 || rr[y * nn + x] > 14) continue;
         var s9 = 0, a9, b9;
         for (b9 = -1; b9 <= 1; b9++) for (a9 = -1; a9 <= 1; a9++) { var q9 = (y + b9) * nn + x + a9; s9 += win[q9] - bk - amp * Math.pow(1 + rr[q9] * rr[q9] / al2, -bt); }
         if (s9 > 9 * 0.05 * amp) skip = true;
      }
      if (skip) continue;
      var sk = DS_cleanSky(win, rr, all, nn, nn, x0, y0, S0, S1, bg);
      for (b = 0; b < NB; b++) vals[b].length = 0;
      for (y = 0; y < nn; y++) for (x = 0; x < nn; x++) {
         var q = y * nn + x, r0 = rr[q];
         if (r0 < 3 || r0 >= 0.5 * NB) continue;
         var ex = x - x0, ey = y - y0, lat = 1e300;
         for (g = 0; g < na; g++) lat = Math.min(lat, Math.abs(-ex * su[g] + ey * cu[g]));
         if (lat <= 2 && r0 >= 4) continue;
         vals[Math.floor(r0 / 0.5)].push(win[q] - (sk.c0 + sk.c1 * ex + sk.c2 * ey));
      }
      var pr = new Float64Array(NB), Fn = 0;
      for (b = 0; b < NB; b++) {
         var rb = (b + 0.5) * 0.5;
         if (rb < 3) pr[b] = amp * Math.pow(1 + rb * rb / al2, -bt) + bk - sk.c0;
         else pr[b] = vals[b].length >= 3 ? DS_arrMedian(vals[b]) : NaN;
         if (pr[b] === pr[b] && rb < 30) Fn += Math.PI * rb * pr[b];
      }
      if (!(Fn > 0)) continue;
      for (b = 0; b < NB; b++) pr[b] /= Fn;
      profs.push(pr);
   }
   var ns = profs.length;
   if (ns < 10) return null;
   var col = new Float64Array(ns), sc = new Float64Array(ns), xs = [], ys = [];
   for (b = 0; b < NB; b++) {
      var m = 0;
      for (j = 0; j < ns; j++) if (profs[j][b] === profs[j][b]) col[m++] = profs[j][b];
      var md = m >= 3 ? DS_median(col, 0, m, sc) : NaN;
      if (md === md) { xs.push((b + 0.5) * 0.5); ys.push(md); }
   }
   var fr = [], fl = [], best = null, iq;
   for (b = 0; b < xs.length; b++) if (xs[b] >= 20 && xs[b] <= 40 && ys[b] > 0) { fr.push(xs[b]); fl.push(Math.log(ys[b])); }
   if (fr.length < 5) return null;
   for (iq = 0; iq <= 350; iq++) {
      var qg = -6 + 0.01 * iq, ring = 2 * (Math.pow(S1, qg + 2) - Math.pow(S0, qg + 2)) / ((qg + 2) * (S1 * S1 - S0 * S0)), lg = [], lc = 0, e2 = 0;
      for (b = 0; b < fr.length; b++) { lg.push(Math.log(Math.pow(fr[b], qg) - ring)); lc += fl[b] - lg[b]; }
      lc /= fr.length;
      for (b = 0; b < fr.length; b++) e2 += (fl[b] - lc - lg[b]) * (fl[b] - lc - lg[b]);
      if (!best || e2 < best.e) best = { e: e2, q: qg, c: Math.exp(lc), back: Math.exp(lc) * ring };
   }
   var qt = best.q, cq = best.c, back = best.back;
   var nR = Math.round(rmax / 0.25) + 1, p = new Float64Array(nR), tot = 0, pm = 0, im = 0;
   for (i = 0; i < nR; i++) {
      var R = i * 0.25, t = DS_clip((R - 25) / 10, 0, 1), val = (t < 1 ? (1 - t) * (DS_interp1(xs, ys, R) + back) : 0) + (t > 0 ? t * cq * Math.pow(R, qt) : 0);
      if (R > 0.8 * rmax) val *= 0.5 * (1 + Math.cos(Math.PI * (R - 0.8 * rmax) / (0.2 * rmax)));
      p[i] = val > 0 ? val : 0;
      tot += 2 * Math.PI * R * p[i] * 0.25 * (i === nR - 1 ? 0.5 : 1);
   }
   for (i = 0; i < nR; i++) { p[i] /= tot; if (p[i] > pm) { pm = p[i]; im = i; } }
   var fwhm = NaN;
   for (i = im + 1; i < nR; i++) if (p[i] < 0.5 * pm) { fwhm = 2 * 0.25 * (i - 1 + (p[i - 1] - 0.5 * pm) / (p[i - 1] - p[i])); break; }
   return { step: 0.25, p: p, fwhm: fwhm, tail: qt, n: ns };
}
// The dome of the aesthetic top: a such that knee + a ln(1 + (smax - knee) / a) = top (bisection in log a: the left side
// grows with a, from knee towards smax); 0 when smax <= top (nothing to round).
function DS_domeScale(smax, top, knee) {
   if (!(smax > top)) return 0;
   var lo = 1e-12, hi = 1e9, X = smax - knee, it;
   for (it = 0; it < 200; it++) { var a = Math.sqrt(lo * hi); if (a * Math.log(1 + X / a) > top - knee) hi = a; else lo = a; }
   return Math.sqrt(lo * hi);
}
// v minus its 7 x 7 median (the window cut at the box edges) where mask is set, 0 elsewhere.
function DS_hp7(v, w, h, mask) {
   var out = new Float64Array(w * h), buf = new Float64Array(49), x, y, a, b;
   for (y = 0; y < h; y++) for (x = 0; x < w; x++) {
      var i = y * w + x, n = 0;
      if (!mask[i]) continue;
      for (b = Math.max(0, y - 3); b <= Math.min(h - 1, y + 3); b++) for (a = Math.max(0, x - 3); a <= Math.min(w - 1, x + 3); a++) buf[n++] = v[b * w + a];
      out[i] = v[i] - DS_medianInPlace(buf, n);
   }
   return out;
}
// Noise where a rebuilt core meets the output: the robust sd of v minus its 7 x 7 median over the mask, and the
// correlation of horizontal neighbours both in the mask and within 4 sd.  Returns {sd (NaN under 50 px), rho, n}.
function DS_coreNoiseStats(v, w, h, mask) {
   var hp = DS_hp7(v, w, h, mask), N = w * h, a = new Float64Array(N), n = 0, i, x, y;
   for (i = 0; i < N; i++) if (mask[i]) a[n++] = hp[i];
   if (n < 50) return { sd: NaN, rho: 0, n: n };
   var sd = DS_rmadInPlace(a, n), m = 0, sp = 0, sq = 0, spp = 0, sqq = 0, spq = 0;
   for (y = 0; y < h; y++) for (x = 0; x + 1 < w; x++) {
      i = y * w + x;
      if (!mask[i] || !mask[i + 1] || !(Math.abs(hp[i]) < 4 * sd) || !(Math.abs(hp[i + 1]) < 4 * sd)) continue;
      sp += hp[i]; sq += hp[i + 1]; spp += hp[i] * hp[i]; sqq += hp[i + 1] * hp[i + 1]; spq += hp[i] * hp[i + 1]; m++;
   }
   var vp = spp / m - sp * sp / (m * m), vq = sqq / m - sq * sq / (m * m);
   return { sd: sd, rho: m > 30 && vp > 0 && vq > 0 ? (spq / m - sp * sq / (m * m)) / Math.sqrt(vp * vq) : 0, n: n };
}
// Noise for a rebuilt core on a w x h box: white Gaussian (seeded), blurred by the Gaussian whose result shows the
// correlation rho as DS_coreNoiseStats measures it on the mask (bisection on the blur, 0-3 px), scaled to the sd it
// measures there.  Returns {n (Float64Array), blur}.
function DS_coreNoise(w, h, mask, sd, rho, seed) {
   var rnd = DS_rng(seed), N = w * h, z = new Float64Array(N), i, it;
   for (i = 0; i < N; i += 2) {
      var u = rnd(), v = rnd(), rr = Math.sqrt(-2 * Math.log(u + 1e-300));
      z[i] = rr * Math.cos(2 * Math.PI * v);
      if (i + 1 < N) z[i + 1] = rr * Math.sin(2 * Math.PI * v);
   }
   function make(s) { return s > 0.2 ? DS_gaussFilter(z, w, h, s) : z; }
   var blur = 0;
   if (rho > 0.02) {
      var lo = 0, hi = 3;
      if (DS_coreNoiseStats(make(hi), w, h, mask).rho <= rho) blur = hi;
      else {
         for (it = 0; it < 14; it++) { var mid = 0.5 * (lo + hi); if (DS_coreNoiseStats(make(mid), w, h, mask).rho < rho) lo = mid; else hi = mid; }
         blur = 0.5 * (lo + hi);
      }
   }
   var nb = make(blur), st = DS_coreNoiseStats(nb, w, h, mask), f = st.sd > 0 ? sd / st.sd : 0, out = new Float64Array(N);
   for (i = 0; i < N; i++) out[i] = nb[i] * f;
   return { n: out, blur: blur };
}
// Star k's core rebuilt.  ctx: {A, W, H, out, rem, keep (DS_coreKeep), sig, bg, max (the image's), fw, angles (deg),
// stars: [{cx, cy, rs, plateau, rc, flux}], q (core taper, 10), profile (DS_coreProfile), mode ('scientific' |
// 'aesthetic'), compression (0.5), seed}.  Writes out and rem (out = A - rem) where it changes them.  Returns a summary,
// or {k, skipped: why}.
function DS_rebuildCore(ctx, k) {
   var C = DS_CORES, W = ctx.W, H = ctx.H, A = ctx.A, s = ctx.stars[k], rc = s.rc, sig = ctx.sig, prof = ctx.profile, mx = ctx.max === undefined ? Infinity : ctx.max;
   var x, y, i, j, g;
   // the plateau: within its radius + 3 px of the spike crossing, at 97 % of the brightest pixel there or more
   var rp = Math.max(s.plateau || 0, s.rs || 0) + 3, b0 = DS_rectAround(s.cx, s.cy, rp + 1, W, H, true), Lmax = -Infinity;
   for (y = b0.y0; y < b0.y1; y++) for (x = b0.x0; x < b0.x1; x++) if ((x - s.cx) * (x - s.cx) + (y - s.cy) * (y - s.cy) <= rp * rp && A[y * W + x] > Lmax) Lmax = A[y * W + x];
   var pv = [], sx = 0, sy = 0, nflat = 0;
   for (y = b0.y0; y < b0.y1; y++) for (x = b0.x0; x < b0.x1; x++) {
      var a0 = A[y * W + x];
      if ((x - s.cx) * (x - s.cx) + (y - s.cy) * (y - s.cy) > rp * rp || !(a0 >= C.plat * Lmax)) continue;
      pv.push(a0); sx += x; sy += y;
      if (a0 >= C.flat * Lmax) nflat++;
   }
   if (nflat < C.nflat) return { k: k, skipped: 'not saturated (' + nflat + ' px within 2 % of its peak)' };
   var pcx = sx / pv.length, pcy = sy / pv.length, onPlateau = Math.sqrt((pcx - s.cx) * (pcx - s.cx) + (pcy - s.cy) * (pcy - s.cy)) <= Math.max(2, 0.5 * s.rs);
   if (!onPlateau) { pcx = s.cx; pcy = s.cy; }
   var Lsat = DS_arrMedian(pv), kb = ctx.keep[k], q = ctx.q || 10;
   function Kat(xg, yg) {   // the light the core taper kept at (xg, yg)
      var u = xg - kb.x0, v = yg - kb.y0;
      if (u < 0 || v < 0 || u >= kb.w || v >= kb.h) return 0;
      var ex = xg - s.cx, ey = yg - s.cy, rk = Math.sqrt(ex * ex + ey * ey);
      if (rk <= rc) return 0;
      var G = Math.pow(rk / rc, -q);
      return G < 0.999 ? kb.data[v * kb.w + u] * G / (1 - G) : 0;
   }
   // the rest of the output (out - K) to 4 r_c: its sky, and the noise of its ring 1.6-2.4 r_c
   var bs = DS_rectAround(pcx, pcy, C.sky1 * rc + 3, W, H, true), ws = bs.x1 - bs.x0, hs = bs.y1 - bs.y0, Ns = ws * hs;
   if (ws < 16 || hs < 16) return { k: k, skipped: 'too close to the image edge' };
   var na = ctx.angles.length, cu = [], su = [], vr = new Float64Array(Ns), r = new Float64Array(Ns), off = new Uint8Array(Ns), ring = new Uint8Array(Ns);
   for (g = 0; g < na; g++) { cu.push(Math.cos(ctx.angles[g] * Math.PI / 180)); su.push(Math.sin(ctx.angles[g] * Math.PI / 180)); }
   for (y = 0; y < hs; y++) for (x = 0; x < ws; x++) {
      var gx = bs.x0 + x, gy = bs.y0 + y, dx = gx - pcx, dy = gy - pcy, rr = Math.sqrt(dx * dx + dy * dy), ex2 = gx - s.cx, ey2 = gy - s.cy, lat = 1e300;
      i = y * ws + x;
      vr[i] = ctx.out[gy * W + gx] - Kat(gx, gy); r[i] = rr;
      for (g = 0; g < na; g++) lat = Math.min(lat, Math.abs(-ex2 * su[g] + ey2 * cu[g]));
      off[i] = lat > Math.max(3 * ctx.fw, 0.035 * rr) ? 1 : 0;
      ring[i] = rr >= C.ring0 * rc && rr < C.ring1 * rc ? 1 : 0;
   }
   var sky = DS_cleanSky(vr, r, off, ws, hs, pcx - bs.x0, pcy - bs.y0, C.sky0 * rc, C.sky1 * rc, ctx.bg), top = Lsat - sky.c0;
   if (!(top > 10 * sig)) return { k: k, skipped: 'plateau only ' + (top / sig).toFixed(1) + ' sigma above the sky' };
   var nst = DS_coreNoiseStats(vr, ws, hs, ring), nsd = nst.sd > 0 ? nst.sd : sig;
   vr = null; r = null; off = null; ring = null;
   // the synthetic star
   var aest = ctx.mode === 'aesthetic', cmp = DS_clip(ctx.compression === undefined ? 0.5 : ctx.compression, 0, 1), Fs = top / prof.p0, F = s.flux > 0 ? s.flux : Fs;
   var Fu = aest && F > Fs ? Fs * Math.pow(F / Fs, 1 - cmp) : F, raised = !(Fu >= Fs);
   if (raised) Fu = Fs;
   var knee = C.knee * top, da = aest ? DS_domeScale(Fu * prof.p0, top, knee) : 0;
   function Sp(rq) { var S = Fu * prof.at(rq); return aest ? (da > 0 && S > knee ? knee + da * Math.log(1 + (S - knee) / da) : S) : (S < top ? S : top); }
   var rb0 = C.blend0 * rc, rb1 = C.blend1 * rc, reach = rb1, lim = Math.min(prof.rmax, C.rmax);
   while (reach < lim && Sp(reach) >= C.eps * sig) reach += 1;
   // the noise of the zone within 1.6 r_c
   var bn = DS_rectAround(pcx, pcy, rb1 + 4, W, H, true), wn = bn.x1 - bn.x0, hn = bn.y1 - bn.y0, zone = new Uint8Array(wn * hn);
   for (y = 0; y < hn; y++) for (x = 0; x < wn; x++) { var zx = bn.x0 + x - pcx, zy = bn.y0 + y - pcy; zone[y * wn + x] = zx * zx + zy * zy < rb1 * rb1 ? 1 : 0; }
   var nz = DS_coreNoise(wn, hn, zone, nsd, nst.rho, (ctx.seed || C.seed) + 7919 * k);
   // v = S' + sky + w (out - K - sky) + sqrt(1 - w^2) n within 1.6 r_c, out - K + S' beyond
   var bb = DS_rectAround(pcx, pcy, Math.max(C.sky1 * rc + 3, reach + 1), W, H, true), light = 0, added = 0, nchg = 0;
   for (y = bb.y0; y < bb.y1; y++) for (x = bb.x0; x < bb.x1; x++) {
      var px = x - pcx, py = y - pcy, rq = Math.sqrt(px * px + py * py), S2 = Sp(rq), val, o;
      j = y * W + x; o = ctx.out[j];
      if (rq >= rb1) val = o - Kat(x, y) + S2;
      else {
         var t = DS_clip((rq - rb0) / (rb1 - rb0), 0, 1), wb = t * t * (3 - 2 * t), sk = sky.c0 + sky.c1 * px + sky.c2 * py;
         val = S2 + sk + wb * (o - Kat(x, y) - sk) + Math.sqrt(1 - wb * wb) * nz.n[(y - bn.y0) * wn + x - bn.x0];
         if (wb === 0 && val > Lsat) val = Lsat;
      }
      if (val > mx) val = Math.max(o, mx);
      light += S2;
      if (DS_f32(val) === o) continue;
      ctx.rem[j] = A[j] - val; ctx.out[j] = A[j] - ctx.rem[j]; added += ctx.out[j] - o; nchg++;
   }
   return { k: k, F: F, Fu: Fu, Fs: Fs, raised: raised, Lsat: Lsat, top: top, sky: sky.c0, cx: pcx, cy: pcy, shift: [pcx - s.cx, pcy - s.cy], onPlateau: onPlateau, nflat: nflat,
            blend: [rb0, rb1], reach: reach, noise: nsd / sig, rho: nst.rho, blur: nz.blur, light: light, added: added, changed: nchg, box: bb };
}
// Step 9 for every fitted star, brightest first.  ctx: as DS_rebuildCore's, with log and abort.  Returns the summaries.
function DS_rebuildCores(ctx) {
   var log = ctx.log || function () {}, out = [], k, aest = ctx.mode === 'aesthetic';
   var pn = ctx.profile.kind === 'image' ? 'profile from the image' : ctx.profile.kind === 'gaussian' ? 'Gaussian' : 'Moffat';
   var how = aest ? 'aesthetic, compression ' + DS_clip(ctx.compression === undefined ? 0.5 : ctx.compression, 0, 1).toFixed(2) : 'scientific';
   for (k = 0; k < ctx.stars.length; k++) {
      var t0 = Date.now(), res = DS_rebuildCore(ctx, k);
      out.push(res);
      if (res.skipped) log('core of star ' + (k + 1) + ' kept: ' + res.skipped);
      else log('core of star ' + (k + 1) + ' rebuilt (' + pn + ', ' + how + '): flux ' + res.F.toPrecision(4) +
               (res.Fu !== res.F ? ' -> ' + res.Fu.toPrecision(4) + (res.raised ? ' (raised to what its plateau needs)' : '') : '') + ', ' +
               (aest ? 'peak rounded to' : 'top clipped at') + ' the plateau ' + res.Lsat.toPrecision(4) + ' (' + (res.top / ctx.sig).toFixed(0) + ' sigma above the sky); ' +
               (res.onPlateau ? 'centred on the plateau, (' + res.shift[0].toFixed(2) + ', ' + res.shift[1].toFixed(2) + ') px from the spike crossing' : 'centred on the spike crossing (plateau lopsided)') +
               '; blended into the output at ' + res.blend[0].toFixed(1) + '-' + res.blend[1].toFixed(1) + ' px, its light out to ' + res.reach.toFixed(0) + ' px; noise ' +
               res.noise.toFixed(2) + ' sigma, blur ' + res.blur.toFixed(2) + ' px (' + ((Date.now() - t0) / 1000).toFixed(1) + ' s)');
      if (ctx.abort && ctx.abort()) throw new Error('aborted');
   }
   return out;
}

// The output from the removed model rem (Float32Array) and its halo part hp: rem - hp is the spike part.  P: {mode,
// strength (spikes), haloMode, haloStrength, excess}; bg: sky level.  Writes out = A - removed and replaces rem by what
// was removed: f_s (rem - hp) + f_h hp, f = strength ('full') or DS_attenuation ('attenuate'; the halo against the sky,
// the spikes against the sky plus the halo under them).  parts (optional, for the clean-up): {spike, kept}, Float32Arrays
// W x H that receive the spike part of what was removed, f_s (rem - hp), and the light the settings keep, (1 - f_s)
// (rem - hp) + (1 - f_h) hp (kept may be null; spike may be hp itself: each hp value is read before it is replaced).
function DS_compose(A, rem, hp, bg, P, out, parts) {
   var ex = P.excess === undefined ? 0.10 : P.excess, n = rem.length, i;
   var sAtt = P.mode === 'attenuate', sS = P.strength === undefined ? 1 : P.strength, hAtt = P.haloMode === 'attenuate', hS = P.haloStrength === undefined ? 1 : P.haloStrength;
   var spk = parts ? parts.spike : null, kp = parts ? parts.kept : null;
   for (i = 0; i < n; i++) {
      if (rem[i] === 0) { out[i] = A[i]; if (spk) spk[i] = 0; if (kp) kp[i] = 0; continue; }
      var h = hp ? hp[i] : 0, s = rem[i] - h, tot = rem[i];
      var fh = hAtt ? DS_attenuation(h, bg, ex, hS) : hS, fs = sAtt ? DS_attenuation(s, bg + Math.max(h, 0), ex, sS) : sS;
      rem[i] = fs * s + fh * h;
      out[i] = A[i] - rem[i];
      if (spk) spk[i] = fs * s;
      if (kp) kp[i] = tot - rem[i];
   }
}

// ---------------------------------------------------------------------------
// The whole processing of a mono master A (W x H): star finding and starting values, joint fit of spikes and halos
// (angle clusters per direction: the master alone tells the spread of the spike angles between the subs), correction per
// arm, removed model; then the output = A - f_s spikes - f_h halo, the removed model split into its spike part (spikes and
// stubs) and its halo part (halo and rays), each with its own mode and strength: 'full' (f = strength) or 'attenuate'
// (f from DS_attenuation: leave the part whose noise would still look natural).  The halo is attenuated against the sky;
// the spikes against the sky plus the halo under them, whose photon noise their surroundings carry whatever is done
// with the halo.  The joint fit makes runs until one moves the spike model by less than 0.25 local noise sd (99th
// percentile; at most 10 runs): on the red NGC 1760 master the moves fall by about half per run (11, 2.5, 1.2, 0.53, 0.22).
// Then the removed area is cleaned up around every fitted star (step 8, DS_cleanUp: grain evened out, the lines along the
// spikes smoothed across them, dark patches filled); out = A - removed still holds, pixel for pixel.  On request
// (P.coreRebuild, with the halos fully removed) the saturated cores are then rebuilt as synthetic stars (step 9,
// DS_rebuildCores); out = A - removed still holds.
// P: {F (focal length, m), pix (pixel size, m), D (aperture, m), eps (central obstruction, diameter ratio), lam: [nm, nm]
//     (filter band), kind ('full': vanes across the aperture, 4-spike spiders; 'radial': vanes from the obstruction to the
//     rim, e.g. 3 vanes and 6 spikes; 'centred'), double (double vanes), sepGuess (their plate spacing, mm), ndir, nst (5),
//     rmaxCap (1500 px), mode and strength (the spikes: 'full' | 'attenuate', 1), haloMode and haloStrength (the halo:
//     'full' | 'attenuate', 1), excess (0.10, both), cleanUp (true; false only in the tests: the output of 0.10),
//     coreRebuild (false), coreProfile ('moffat' | 'gaussian' | 'image'), coreMode ('aesthetic' | 'scientific'),
//     coreCompression (0.5)}
// Returns {out, removed (Float32Array: what was subtracted, out = A - removed), table: [{cx, cy, flux, rs, rin, rc, R, Rp,
//          core (step 9's summary)}], found (DS_findStars), fit (DS_jointFit), post (DS_removedModel; its removed array is
//          the one returned), cores (step 9's summaries, or null)}.
// ---------------------------------------------------------------------------
function DS_despike(A, W, H, P, log, abort) {
   log = log || function () {};
   var t0 = Date.now(), i, k, halo = { Q: 1.12, MMAX: 4, curv: 0.3, ridge: 1.0 };
   function el() { return ((Date.now() - t0) / 1000).toFixed(0) + ' s'; }
   var optics = { F: P.F, pix: P.pix, D: P.D, eps: P.eps, lam: P.lam, kind: P.kind };
   var F = DS_findStars(A, W, H, { optics: optics, double: P.double, sepGuess: P.sepGuess, ndir: P.ndir, nst: P.nst || 5, rmaxCap: P.rmaxCap || 1500, log: log, abort: abort });
   var K = F.stars.length, G = F.axes.length, two = P.kind === 'full', L = DS_jointLayout(K, G, two, !!P.double, true);
   var prob = { optics: { F: P.F, pix: P.pix, D: P.D, eps: P.eps, lam: P.lam, rmax: F.rmax + 10, kind: P.kind === 'radial' ? 'radial' : undefined },
                sep: 0, ref: F.axes, two: two, fsep: !!P.double, clusters: true, B: F.bg, sig: F.sig,
                stars: F.stars.map(function (s) { return { x: s.cx, y: s.cy }; }), Q: halo.Q, mmax: halo.MMAX, curv: halo.curv, ridge: halo.ridge };
   var p0 = DS_jointStartFromInv(L, prob.stars, F.col, F.inv, F.fw, F.be, null), bnd = DS_jointBounds(L, F.fw, L.fsep ? p0[L.sep] : 0);
   for (i = 0; i < L.n; i++) p0[i] = DS_clip(p0[i], bnd.lb[i], bnd.ub[i]);
   prob.p0 = p0; prob.lb = bnd.lb; prob.ub = bnd.ub; prob.tables = new DS_SpikeTables(prob.optics);
   var u0 = DS_jointDirs(L, p0, prob), comps0 = prob.tables.components(u0.dirs, u0.ker, u0.sep);
   prob.sets = F.stars.map(function (s, k2) {
      var Rp = Math.min(Math.max(s.R, 250), F.rmax), rc = DS_jointPatchRect(s.cx, s.cy, Rp, W, H), pw = rc.x1 - rc.x0, ph = rc.y1 - rc.y0, x, y;
      var Ap = new Float64Array(pw * ph);
      for (y = 0; y < ph; y++) for (x = 0; x < pw; x++) Ap[y * pw + x] = A[(rc.y0 + y) * W + rc.x0 + x];
      var PS = DS_jointPixelSet(Ap, pw, ph, rc.x0, rc.y0, { cx: s.cx, cy: s.cy, rin: s.rin, R: s.R }, F.axes, F.fw, F.sig,
                                { comps: comps0, amp: Math.exp(p0[L.lga + k2]), cx: s.cx, cy: s.cy }, Rp, DS_haloNodes(s.rin, Rp * 1.0001, halo.Q), k2);
      return { x: PS.x, y: PS.y, d: PS.d, cx: PS.cx, cy: PS.cy, nodes: PS.nodes, h0: PS.h0 };
   });
   log('joint fit of the spikes and halos of ' + K + ' stars (' + el() + ')');
   var R = DS_jointFit(prob, { outer: 2, outerMax: 10, moveTol: 0.25, maxEval: 40, log: log, abort: abort });
   var comps = R.tables.components(R.dirs, R.ker, R.sep), stars = [], halos = [], corr = [], img = { data: A, w: W, h: H, x0: 0, y0: 0 };
   log('vane widths ' + R.dirs.map(function (d) { return d.w.map(function (v) { return v.toFixed(3); }).join('/'); }).join(' ') + ' mm' +
       (L.fsep ? ', plate spacing ' + (R.sep * 1e3).toFixed(2) + ' mm' : '') + ', spike kernel ' + R.ker[0].toFixed(2) + ' px (beta ' + R.ker[1].toFixed(2) + ') (' + el() + ')');
   for (k = 0; k < K; k++) {
      stars.push({ cx: R.stars[k].cx, cy: R.stars[k].cy, amp: R.stars[k].amp, R: F.stars[k].R, rin: F.stars[k].rin });
      halos.push({ Q: halo.Q, MMAX: halo.MMAX, cx: prob.sets[k].cx, cy: prob.sets[k].cy, nodes: prob.sets[k].nodes, beta: Array.prototype.slice.call(R.betas[k]) });
   }
   for (k = 0; k < K; k++) corr.push(DS_armCorrect(img, stars, k, comps, { W: W, H: H, sig: F.sig, bg0: F.bg, fw: F.fw, halo: halos[k], bgf: 0.01, log: function () {} }));
   log('correction per arm (' + el() + ')');
   var post = DS_removedModel({ A: A, W: W, H: H, sig: F.sig, bg0: F.bg, fw: F.fw, comps: comps, angles: R.dirs.map(function (d) { return d.angle; }),
                                stars: stars, halos: halos, corr: corr, q: 10, log: log, abort: abort, skyPrior: P.skyPrior !== false, splitHalo: true });
   var rem = post.removed, out = new Float32Array(W * H), clean = P.cleanUp !== false, cores = DS_coresWanted(P);
   var keeps = P.mode === 'attenuate' || P.haloMode === 'attenuate' || (P.strength !== undefined && P.strength !== 1) || (P.haloStrength !== undefined && P.haloStrength !== 1);
   var kept = (clean || cores.on) && keeps ? new Float32Array(W * H) : null;
   DS_compose(A, rem, post.haloPart, F.bg, P, out, clean || cores.on ? { spike: post.haloPart, kept: kept } : null);
   var coreKeep = cores.on ? DS_coreKeep(rem, kept, W, H, stars, post.rc) : null;   // before the clean-up changes rem
   if (clean) {   // post.haloPart now holds the spike part of what was removed
      DS_cleanUp({ A: A, W: W, H: H, out: out, rem: rem, spike: post.haloPart, kept: kept, sig: F.sig, bg: F.bg, fw: F.fw, angles: R.dirs.map(function (d) { return d.angle; }),
                   stars: stars.map(function (s, k2) { var hk = post.halos[k2]; return { cx: s.cx, cy: s.cy, R: s.R, Rp: hk.nodes[hk.nodes.length - 1] }; }),
                   rc: post.rc, q: 10, log: log, abort: abort });
      log('removed area cleaned up (' + el() + ')');
   }
   post.haloPart = null; kept = null;
   // total flux of a star: its amplitude times the geometric mean of the directions' relative amplitudes (the first
   // direction is the fit's reference at 1; the tables are in units of the star's flux, so a perfect model has all at 1)
   var gm = 0, table = [];
   for (k = 0; k < R.dirs.length; k++) gm += Math.log(R.dirs[k].amp) / R.dirs.length;
   for (k = 0; k < K; k++) {
      var hk = post.halos[k];
      table.push({ cx: stars[k].cx, cy: stars[k].cy, flux: stars[k].amp * Math.exp(gm), rs: F.stars[k].rs, rin: stars[k].rin, rc: post.rc[k], R: stars[k].R, Rp: hk.nodes[hk.nodes.length - 1] });
   }
   // step 9 (an option): the saturated cores rebuilt
   var coreRes = null;
   if (cores.why) log('saturated cores not rebuilt: ' + cores.why);
   if (cores.on) {
      var angles = R.dirs.map(function (d) { return d.angle; }), kind = P.coreProfile === 'image' || P.coreProfile === 'gaussian' ? P.coreProfile : 'moffat', emp = null;
      if (kind === 'image') {
         emp = DS_empiricalPSF(A, W, H, { bg: F.bg, sig: F.sig, max: F.max, fw: F.fw, angles: angles, avoid: table.map(function (t) { return { cx: t.cx, cy: t.cy, r: 0.75 * t.Rp + 60 }; }) });
         if (emp) log('profile from the image: ' + emp.n + ' unsaturated stars, FWHM ' + emp.fwhm.toFixed(2) + ' px, wing r^' + emp.tail.toFixed(2) + ' beyond 30 px (' + el() + ')');
         else { kind = 'moffat'; log('warning: too few isolated unsaturated stars for the profile from the image (10 needed): the seeing Moffat is used'); }
      }
      coreRes = DS_rebuildCores({ A: A, W: W, H: H, out: out, rem: rem, keep: coreKeep, sig: F.sig, bg: F.bg, max: F.max, fw: F.fw, angles: angles,
                                  stars: table.map(function (t, k2) { return { cx: t.cx, cy: t.cy, rs: t.rs, plateau: post.plateau[k2], rc: t.rc, flux: t.flux }; }),
                                  q: 10, profile: DS_coreProfile(kind, F.fw, F.be, emp), mode: P.coreMode === 'scientific' ? 'scientific' : 'aesthetic',
                                  compression: P.coreCompression, log: log, abort: abort });
      for (k = 0; k < K; k++) table[k].core = coreRes[k];
      log('saturated cores rebuilt (' + el() + ')');
   }
   log('done (' + el() + ')');
   return { out: out, removed: rem, table: table, found: F, fit: R, post: post, cores: coreRes, coreProfile: coreRes ? kind : null };
}

// ---------------------------------------------------------------------------
// Protected core and taper (prototype spikes_inner.py / writexisf.py).
// r_c = max(plateau + 1.5 fwhm, 2 fwhm, 0.6 rin): the star's core is kept untouched inside r_c; outside, the removed model
// is multiplied by 1 - (r/r_c)^-q (q = 10 leaves 10 % at 1.26 r_c).
// ---------------------------------------------------------------------------
function DS_protectedCore(plateau, fwhm, rin) { return Math.max(plateau + 1.5 * fwhm, 2 * fwhm, 0.6 * rin); }
function DS_keepFraction(r, rc, q) { return r < rc ? 1 : Math.pow(r / rc, -q); }

// ============================================================================
// ==== CORE END
// ============================================================================

// ============================================================================
// PJSR GLUE: read the master, run the core, write the despiked image and the removed model, print the star table.
// ============================================================================

// Parameters as the user gives them (millimetres, micrometres, nanometres); defaults of the dialog (a 356 mm / 2563 mm
// corrected Dall-Kirkham with a 4-vane spider and a red filter, until the user's own values are saved).
function DS_defaults() {
   return {
      aperture: 356,            // mm
      focal: 2563,              // mm
      obstruction: 0.48,        // central obstruction, diameter ratio
      pixel: 3.76,              // um
      lam0: 600, lam1: 700,     // filter band, nm
      vanes: "full",            // "full": vanes across the aperture (4 spikes per pair); "radial": vanes from the obstruction to the rim
      double: false,            // double vanes (two plates per vane)
      spacing: 15,              // their plate spacing, mm (approximate)
      directions: 0,            // number of spike directions; 0 = found from the image (vanes across the aperture: a cross)
      stars: 5,                 // stars in the joint fit
      maxRadius: 1500,          // px, longest spike modelled
      mode: "full",             // spikes: "full" removal, or "attenuate" (leave what would still look like natural noise)
      strength: 1.0,            // spikes: fraction removed
      haloMode: "full",         // halos: "full" or "attenuate"
      haloStrength: 1.0,        // halos: fraction removed (0 keeps them)
      excess: 0.10,             // allowed noise excess in attenuate mode
      coreRebuild: false,       // saturated cores rebuilt as synthetic stars, last (needs the halos fully removed)
      coreProfile: "moffat",    // their profile: "moffat" (the seeing), "gaussian" (same FWHM), "image" (its unsaturated stars)
      coreMode: "aesthetic",    // their flux: "scientific" (measured from the spikes) or "aesthetic" (compressed)
      coreCompression: 0.5,     // aesthetic: 0 = the measured flux, 1 = every one as a star just reaching saturation (log scale)
      wantRemoved: true         // also open the removed model
   };
}
// Core parameters (SI units) from the user's.
function DS_coreParams(P) {
   return { F: P.focal * 1e-3, pix: P.pixel * 1e-6, D: P.aperture * 1e-3, eps: P.obstruction, lam: [P.lam0, P.lam1], kind: P.vanes,
            double: P.double, sepGuess: P.double ? P.spacing : 0, ndir: P.directions > 0 ? P.directions : undefined, nst: P.stars,
            rmaxCap: P.maxRadius, mode: P.mode, excess: P.excess, strength: P.strength, haloMode: P.haloMode, haloStrength: P.haloStrength,
            skyPrior: P.skyPrior !== false, cleanUp: P.cleanUp !== false,
            coreRebuild: !!P.coreRebuild, coreProfile: P.coreProfile, coreMode: P.coreMode, coreCompression: P.coreCompression };
}
function DS_readChannel(image, c) {
   var W = image.width, H = image.height, r = new Rect(0, 0, W, H), a = new Float32Array(W * H);
   try { image.getSamples(a, r, c); return a; }
   catch (e) {
      var t = [];
      image.getSamples(t, r, c);
      for (var i = 0; i < t.length; ++i) a[i] = t[i];
      return a;
   }
}
function DS_writeChannel(image, a, c) {
   var r = new Rect(0, 0, image.width, image.height);
   try { image.setSamples(a, r, c); }
   catch (e) {
      var t = new Array(a.length);
      for (var i = 0; i < a.length; ++i) t[i] = a[i];
      image.setSamples(t, r, c);
   }
}
function DS_uniqueId(base) {
   var id = base.replace(/[^A-Za-z0-9_]/g, "_"), n = 1, cand;
   if (!/^[A-Za-z_]/.test(id)) id = "_" + id;
   cand = id;
   while (!ImageWindow.windowById(cand).isNull) cand = id + (++n);
   return cand;
}
// The removal settings in words (used: the profile the cores were rebuilt with, once known).
function DS_removalText(P, used) {
   function one(mode, s) { return (mode === "attenuate" ? "attenuated" : "full removal") + ", strength " + s.toFixed(2); }
   var hs = P.haloStrength === undefined ? 1 : P.haloStrength;
   return "spikes " + one(P.mode, P.strength) + "; halos " + (hs > 0 ? one(P.haloMode, hs) : "kept") +
          (P.mode === "attenuate" || (P.haloMode === "attenuate" && hs > 0) ? "; noise excess " + P.excess.toFixed(2) : "") +
          (P.cleanUp === false ? "" : "; removed area cleaned up") + (DS_coresWanted(P).on ? "; " + DS_coreText(P, used) : "");
}
function DS_coreText(P, used) {
   var k = used || P.coreProfile, c = P.coreCompression === undefined ? 0.5 : P.coreCompression;
   return "saturated cores rebuilt (" + (k === "gaussian" ? "Gaussian" : k === "image" ? "profile from the image" : "Moffat") + ", " +
          (P.coreMode === "scientific" ? "scientific" : "aesthetic, compression " + c.toFixed(2)) + ")";
}
// True when the image's HISTORY says Despike already processed it (a second pass fits spikes that are partly gone).
function DS_alreadyDespiked(win) {
   var kw = [];
   try { kw = win.keywords; } catch (e) {}
   for (var i = 0; i < kw.length; ++i) if (kw[i].name === "HISTORY" && String(kw[i].comment || kw[i].value).indexOf("Despike") === 0) return true;
   return false;
}
function DS_historyKeywords(P, r) {
   var txt = "Despike " + DS_VERSION + ": " + DS_removalText(P, r.coreProfile) + "; D " + P.aperture + " mm, F " + P.focal + " mm, eps " + P.obstruction + ", pix " + P.pixel +
             " um, band " + P.lam0 + "-" + P.lam1 + " nm, " + P.vanes + (P.double ? " double vanes " + P.spacing + " mm" : " vanes") +
             "; " + r.table.length + " stars, directions " + r.found.axes.map(function (a) { return a.toFixed(2); }).join(" ") + " deg";
   var kw = [];
   for (var i = 0; i < txt.length; i += 70) kw.push(new FITSKeyword("HISTORY", "", txt.substring(i, i + 70)));
   return kw;
}
function DS_newWindow(W, H, id, data, keywords) {
   var w = new ImageWindow(W, H, 1, 32, true, false, DS_uniqueId(id));
   w.mainView.beginProcess(UndoFlag_NoSwapFile);
   DS_writeChannel(w.mainView.image, data, 0);
   w.mainView.endProcess();
   if (keywords) try { w.keywords = keywords; } catch (e) {}
   w.show();
   return w;
}
// Star table: position, total flux (from the spike amplitude: valid also for saturated stars), saturated radius, inner
// radius of the fit, protected core, spike and halo extents; with the cores rebuilt, the flux given to each ('-': kept).
function DS_starTable(r) {
   var L = ["   star        x         y      flux (total, image units)   sat. r   rin    core r    spike R   halo R" + (r.cores ? "   rebuilt flux" : "")];
   r.table.forEach(function (s, k) {
      function pad(v, n) { v = String(v); while (v.length < n) v = " " + v; return v; }
      L.push(pad(k + 1, 7) + pad(s.cx.toFixed(1), 10) + pad(s.cy.toFixed(1), 10) + pad(s.flux.toPrecision(5), 18) + pad(s.rs.toFixed(1), 19) +
             pad(s.rin.toFixed(1), 6) + pad(s.rc.toFixed(1), 9) + pad(s.R.toFixed(0), 11) + pad(s.Rp.toFixed(0), 9) +
             (r.cores ? pad(s.core && !s.core.skipped ? s.core.Fu.toPrecision(5) : "-", 15) : ""));
   });
   return L;
}
// Runs Despike on the main view of an image window; opens the results.  Returns the core's result.
function DS_run(win, P) {
   var view = win.mainView, img = view.image, W = img.width, H = img.height;
   if (img.numberOfChannels !== 1) throw new Error("Despike works on a mono master (one filter): extract the channels of a colour image first.");
   console.writeln("<b>Despike " + DS_VERSION + "</b> on " + view.id + " (" + W + " x " + H + ")");
   console.writeln("   " + DS_removalText(P));
   console.writeln("   telescope D " + P.aperture + " mm, F " + P.focal + " mm, obstruction " + P.obstruction + ", pixel " + P.pixel + " um; band " + P.lam0 + "-" + P.lam1 +
                   " nm; " + (P.vanes === "radial" ? "radial vanes" : "vanes across the aperture") + (P.double ? ", double (" + P.spacing + " mm)" : "") +
                   "; spike directions " + (P.directions > 0 ? P.directions : "from the image") + "; " + P.stars + " stars; longest spike " + P.maxRadius + " px");
   if (DS_alreadyDespiked(win)) console.warningln("   warning: this image was already processed by Despike (HISTORY): the spikes are partly gone and the fit is not meaningful.");
   var A = DS_readChannel(img, 0);
   function log(s) { console.writeln("   " + s); processEvents(); }
   function abort() { processEvents(); var a = false; try { a = console.abortRequested; } catch (e) {} return a; }
   var r = DS_despike(A, W, H, DS_coreParams(P), log, abort);
   var kw = [];
   try { kw = win.keywords.concat(DS_historyKeywords(P, r)); } catch (e) { kw = DS_historyKeywords(P, r); }
   r.outWindow = DS_newWindow(W, H, view.id + "_despiked", r.out, kw);
   if (P.wantRemoved) r.removedWindow = DS_newWindow(W, H, view.id + "_despike_removed", r.removed, DS_historyKeywords(P, r));
   console.writeln("");
   DS_starTable(r).forEach(function (l) { console.writeln(l); });
   return r;
}
// ============================================================================
// DIALOG
// ============================================================================
// Filter bands (nm).  Broadband: the usual cut-ons; narrowband: 7 nm around the line.  Editable in the dialog.
var DS_FILTERS = [
   { name: "Luminance (400-700 nm)", lam: [400, 700], keys: ["L", "LUM", "LUMINANCE", "CLEAR"] },
   { name: "Red (600-700 nm)", lam: [600, 700], keys: ["R", "RED"] },
   { name: "Green (500-600 nm)", lam: [500, 600], keys: ["G", "GREEN"] },
   { name: "Blue (400-500 nm)", lam: [400, 500], keys: ["B", "BLUE"] },
   { name: "H-alpha (653-660 nm)", lam: [653, 660], keys: ["HA", "H-ALPHA", "HALPHA", "H_ALPHA"] },
   { name: "OIII (497-504 nm)", lam: [497, 504], keys: ["OIII", "O3", "O-III"] },
   { name: "SII (668-675 nm)", lam: [668, 675], keys: ["SII", "S2", "S-II"] },
   { name: "Custom band", lam: null, keys: [] }
];
var DS_VANES = [
   { key: "full", name: "Vanes across the aperture (e.g. 4-vane cross: 4 spikes)" },
   { key: "radial", name: "Radial vanes, obstruction to rim (e.g. 3 vanes: 6 spikes)" }
];
var DS_MODES = [
   { key: "full", name: "Full removal (star cores kept)" },
   { key: "attenuate", name: "Attenuate (leave what looks like natural noise)" }
];
var DS_CORE_PROFILES = [
   { key: "moffat", name: "Moffat: the seeing of this image" },
   { key: "gaussian", name: "Gaussian of the same FWHM (compact, hard edge)" },
   { key: "image", name: "From the image: its unsaturated stars, wing included" }
];
var DS_CORE_MODES = [
   { key: "scientific", name: "Scientific: the flux measured from the spikes" },
   { key: "aesthetic", name: "Aesthetic: bright stars compressed, rounded top" }
];
var DS_SETTINGS_KEY = "Despike/";
function DS_settingsDefaults() {
   var P = DS_defaults();
   P.filter = 1; P.skyPrior = true; P.uiExpanded = "about,telescope,spider,filter,removal,cores";
   return P;
}
function DS_loadSettings(P) {
   for (var k in P) {
      var t = typeof P[k], dt = (t === "boolean") ? DataType_Boolean : (t === "string") ? DataType_String : DataType_Double;
      try { var v = Settings.read(DS_SETTINGS_KEY + k, dt); if (Settings.lastReadOK && v !== null && v !== undefined) P[k] = v; } catch (e) {}
   }
}
function DS_saveSettings(P) {
   for (var k in P) {
      var t = typeof P[k], dt = (t === "boolean") ? DataType_Boolean : (t === "string") ? DataType_String : DataType_Double;
      try { Settings.write(DS_SETTINGS_KEY + k, dt, P[k]); } catch (e) {}
   }
}
// Telescope, pixel size and filter from the image's FITS keywords (FOCALLEN, APTDIA in mm; XPIXSZ in um, as written by
// the acquisition software, binning included; FILTER).  Returns the list of what was found.
function DS_fromKeywords(win, P) {
   var found = [], kw = [];
   try { kw = win.keywords; } catch (e) {}
   function val(k) { var v = (k.strippedValue !== undefined) ? k.strippedValue : String(k.value).replace(/'/g, ""); return String(v).trim(); }
   for (var i = 0; i < kw.length; ++i) {
      var n = kw[i].name, v = val(kw[i]), x = parseFloat(v);
      if (n === "FOCALLEN" && x > 0) { P.focal = x; found.push("focal length " + x + " mm"); }
      else if (n === "APTDIA" && x > 0) { P.aperture = x; found.push("aperture " + x + " mm"); }
      else if (n === "XPIXSZ" && x > 0) { P.pixel = x; found.push("pixel " + x + " um"); }
      else if (n === "FILTER") {
         var f = v.toUpperCase().replace(/\s+/g, "");
         for (var j = 0; j < DS_FILTERS.length; ++j) if (DS_FILTERS[j].keys.indexOf(f) >= 0) {
            P.filter = j; P.lam0 = DS_FILTERS[j].lam[0]; P.lam1 = DS_FILTERS[j].lam[1]; found.push("filter " + v); break;
         }
      }
   }
   return found;
}
// What is wrong with the parameters for this view (empty string when fine).
function DS_checkParams(P, view) {
   if (!view || view.isNull) return "Select a target image.";
   if (view.image.numberOfChannels !== 1) return "Despike works on a mono master (one filter): extract the channels of a colour image first.";
   if (!(P.lam1 > P.lam0)) return "The filter band must go from a shorter to a longer wavelength.";
   if (!(P.obstruction > 0 && P.obstruction < 0.9)) return "The central obstruction (diameter ratio) must be between 0 and 0.9.";
   if (!(P.aperture > 0 && P.focal > 0 && P.pixel > 0)) return "Aperture, focal length and pixel size must be positive.";
   if (P.double && !(P.spacing > 0)) return "Give the approximate plate spacing of the double vanes.";
   return "";
}
function DS_Dialog(P) {
   this.__base__ = Dialog;
   this.__base__();
   var self = this, live = false, syncing = false;
   this.kill = function () { live = false; };
   var labelW = this.font.width("Allowed noise excess (attenuate):") + 8, editW = this.font.width("000000.00");
   function updateEnable() {
      if (!self.ncExcess) return;
      self.ncSpacing.enabled = P.double;
      self.ncExcess.enabled = P.mode === "attenuate" || P.haloMode === "attenuate";
      if (!self.ncCoreComp) return;
      var full = DS_coresWanted({ coreRebuild: true, haloMode: P.haloMode, haloStrength: P.haloStrength }).on, on = full && P.coreRebuild;
      self.cxCores.enabled = full;
      self.cbCoreProfile.combo.enabled = on; self.cbCoreMode.combo.enabled = on;
      self.ncCoreComp.enabled = on && P.coreMode !== "scientific";
   }
   function numeric(parent, label, lo, hi, prec, key, tip, after) {
      var n = new NumericControl(parent);
      n.label.text = label; n.label.minWidth = labelW;
      n.setRange(lo, hi); n.slider.setRange(0, 1000); n.slider.minWidth = 160; n.setPrecision(prec); n.edit.minWidth = editW;
      n.setValue(P[key]); n.toolTip = tip;
      n.onValueUpdated = function (v) { if (!live || syncing) return; P[key] = prec === 0 ? Math.round(v) : v; if (after) after(); };
      return n;
   }
   function check(parent, text, key, tip) {
      var cb = new CheckBox(parent);
      cb.text = text; cb.checked = P[key]; cb.toolTip = tip;
      cb.onCheck = function (v) { if (!live) return; P[key] = v; updateEnable(); };
      return cb;
   }
   function combo(parent, label, items, index, tip, onSel) {
      var c = new ComboBox(parent), l = new Label(parent), s = new HorizontalSizer;
      for (var i = 0; i < items.length; ++i) c.addItem(items[i]);
      c.currentItem = index; c.toolTip = tip;
      c.onItemSelected = function (i) { if (!live) return; onSel(i); updateEnable(); };
      l.text = label; l.minWidth = labelW; l.textAlignment = TextAlign_Right | TextAlign_VertCenter;
      s.spacing = 6; s.add(l); s.add(c, 100);
      return { combo: c, sizer: s };
   }
   this.sectionBars = [];
   function onToggle(bar, begin) {
      if (begin) { bar.expandedState = !bar.expandedState; return; }
      self.setVariableHeight(); self.adjustToContents(); self.setMinHeight();
      P.uiExpanded = self.getExpanded();
   }
   function group(key, title, items) {
      var g = new Control(self);
      g.sizer = new VerticalSizer; g.sizer.margin = 6; g.sizer.spacing = 4;
      for (var i = 0; i < items.length; ++i) g.sizer.add(items[i]);
      var bar = new SectionBar(self, title);
      bar.setSection(g); bar.onToggleSection = onToggle; bar.sectionKey = key; bar.expandedState = true;
      self.sectionBars.push(bar); g.bar = bar;
      return g;
   }
   this.setExpanded = function (list) {
      var keys = "," + list + ",";
      for (var i = 0; i < self.sectionBars.length; ++i) {
         var b = self.sectionBars[i];
         b.expandedState = keys.indexOf("," + b.sectionKey + ",") >= 0;
         if (b.expandedState) b.section.show(); else b.section.hide();
      }
   };
   this.getExpanded = function () {
      var out = [];
      for (var i = 0; i < self.sectionBars.length; ++i) if (self.sectionBars[i].expandedState) out.push(self.sectionBars[i].sectionKey);
      return out.join(",");
   };
   // ---- about
   this.help = new Label(this);
   this.help.frameStyle = FrameStyle_Box; this.help.margin = 6; this.help.wordWrapping = true; this.help.useRichText = true; this.help.minWidth = 560;
   this.help.text = "<b>Despike</b> removes the diffraction spikes of the bright stars of a <i>linear mono master</i>, with their halos, " +
      "rays and the excess near the core along each spike. The spikes are computed from the physics of your telescope (diffraction " +
      "by the spider vanes over the filter band), fitted to the image, then refined arm by arm. The stars' cores are kept, and " +
      "the area the light was taken from is then cleaned up (grain evened out, lines along the spikes smoothed, dark patches filled). " +
      "On request, the saturated cores are rebuilt last as synthetic stars, with the flux measured from the spikes (scientific) " +
      "or with the bright stars compressed (aesthetic). " +
      "It also measures the total flux of each fitted star from its spikes, saturated stars included (star table in the console). " +
      "Give the telescope, the spider and the filter below; the stars and the spike directions are found in the image.";
   this.gHelp = group("about", "About Despike", [this.help]);
   // ---- target
   this.viewList = new ViewList(this);
   this.viewList.getMainViews();
   if (ImageWindow.activeWindow && !ImageWindow.activeWindow.isNull) this.viewList.currentView = ImageWindow.activeWindow.mainView;
   this.btKw = new PushButton(this);
   this.btKw.text = "From image keywords";
   this.btKw.toolTip = "Fill the focal length, aperture, pixel size and filter from the FITS keywords FOCALLEN, APTDIA, XPIXSZ and FILTER " +
      "of the selected image (when the acquisition software wrote them). Check the values: XPIXSZ includes the binning.";
   this.btKw.onClick = function () {
      var v = self.viewList.currentView;
      if (!v || v.isNull) return;
      var f = DS_fromKeywords(v.window, P);
      syncing = true;
      self.ncAperture.setValue(P.aperture); self.ncFocal.setValue(P.focal); self.ncPixel.setValue(P.pixel);
      self.cbFilter.combo.currentItem = P.filter; self.ncLam0.setValue(P.lam0); self.ncLam1.setValue(P.lam1);
      syncing = false;
      (new MessageBox(f.length ? "Read from the keywords: " + f.join(", ") + "." : "No telescope keyword (FOCALLEN, APTDIA, XPIXSZ, FILTER) in this image.",
                      "Despike", StdIcon_Information, StdButton_Ok)).execute();
   };
   var ts = new HorizontalSizer; ts.spacing = 6;
   var tl = new Label(this); tl.text = "Image:"; tl.textAlignment = TextAlign_Right | TextAlign_VertCenter;
   ts.add(tl); ts.add(this.viewList, 100); ts.add(this.btKw);
   this.targetSizer = ts;
   // ---- telescope
   this.ncAperture = numeric(this, "Aperture (mm):", 20, 2000, 1, "aperture", "Clear aperture of the telescope (diameter of the primary).");
   this.ncFocal = numeric(this, "Focal length (mm):", 100, 30000, 1, "focal", "Effective focal length, with any reducer or flattener in place.");
   this.ncObs = numeric(this, "Central obstruction (diameter ratio):", 0, 0.8, 3, "obstruction",
      "Diameter of the secondary obstruction divided by the aperture (e.g. 0.48 for a 356 mm CDK with a 171 mm obstruction).");
   this.ncPixel = numeric(this, "Pixel size (um):", 1, 30, 2, "pixel", "Pixel size of the master, binning included.");
   this.gTel = group("telescope", "Telescope and camera", [this.ncAperture, this.ncFocal, this.ncObs, this.ncPixel]);
   // ---- spider
   var vi = 0;
   for (var q = 0; q < DS_VANES.length; ++q) if (DS_VANES[q].key === P.vanes) vi = q;
   this.cbVanes = combo(this, "Vane layout:", DS_VANES.map(function (v) { return v.name; }), vi,
      "Vanes across the aperture: each vane crosses the obstruction (a 4-vane cross gives 4 spikes). Radial vanes run from " +
      "the obstruction to the rim only (3 vanes give 6 spikes).", function (i) { P.vanes = DS_VANES[i].key; });
   this.cxDouble = check(this, "Double vanes (two plates per vane)", "double",
      "Each vane is made of two parallel plates: the spikes then show interference fringes along their length.");
   this.ncSpacing = numeric(this, "Plate spacing (mm, approximate):", 2, 60, 1, "spacing",
      "Distance between the two plates of a double vane. Needed because the spikes alone hardly tell a spacing from its double; " +
      "the fit searches within +-30 % of this value.");
   this.ncDirs = numeric(this, "Spike directions (0 = from the image):", 0, 8, 0, "directions",
      "Number of spike directions (a 4-vane cross has 2, a 3-vane spider 3). 0 finds them in the image.");
   this.gSpider = group("spider", "Spider", [this.cbVanes.sizer, this.cxDouble, this.ncSpacing, this.ncDirs]);
   // ---- filter
   this.cbFilter = combo(this, "Filter:", DS_FILTERS.map(function (f) { return f.name; }), P.filter,
      "The filter band sets how the spike's fine structure averages out. Choose a preset or give the band below.",
      function (i) { P.filter = i; if (DS_FILTERS[i].lam) { P.lam0 = DS_FILTERS[i].lam[0]; P.lam1 = DS_FILTERS[i].lam[1]; syncing = true; self.ncLam0.setValue(P.lam0); self.ncLam1.setValue(P.lam1); syncing = false; } });
   function custom() { P.filter = DS_FILTERS.length - 1; self.cbFilter.combo.currentItem = P.filter; }
   this.ncLam0 = numeric(this, "Band from (nm):", 300, 1100, 0, "lam0", "Shortest wavelength of the filter band (half transmission).", custom);
   this.ncLam1 = numeric(this, "Band to (nm):", 300, 1100, 0, "lam1", "Longest wavelength of the filter band (half transmission).", custom);
   this.gFilter = group("filter", "Filter", [this.cbFilter.sizer, this.ncLam0, this.ncLam1]);
   // ---- removal
   var mi = P.mode === "attenuate" ? 1 : 0, hi = P.haloMode === "attenuate" ? 1 : 0;
   this.cbMode = combo(this, "Spikes:", DS_MODES.map(function (m) { return m.name; }), mi,
      "The spikes (and their excess near the core). Full removal subtracts their whole model outside the protected star cores. " +
      "Attenuate leaves the part whose photon noise would still look natural against its surroundings (the sky and the halo " +
      "under the spike).", function (i) { P.mode = DS_MODES[i].key; });
   this.ncStrength = numeric(this, "Spike strength:", 0, 1, 2, "strength", "Fraction of the spike model subtracted (1 = all of it).");
   this.cbHalo = combo(this, "Halos:", DS_MODES.map(function (m) { return m.name; }), hi,
      "The halos around the bright stars (with their fine angular structure). Full removal subtracts them outside the protected " +
      "star cores; their photon noise stays, as a slightly grainier disc that noise reduction handles well. Attenuate leaves the " +
      "part whose noise would still look natural against the sky (most of a bright inner halo).", function (i) { P.haloMode = DS_MODES[i].key; });
   this.ncHaloStrength = numeric(this, "Halo strength:", 0, 1, 2, "haloStrength", "Fraction of the halo model subtracted (1 = all of it, 0 keeps the halos).", updateEnable);
   this.ncExcess = numeric(this, "Allowed noise excess (attenuate):", 0.01, 0.5, 2, "excess",
      "Attenuate mode: what remains may raise the local noise by at most this fraction (0.10 = 10 %).");
   this.ncStars = numeric(this, "Stars in the joint fit:", 1, 10, 0, "stars",
      "The brightest stars, fitted together: they set the vane widths, the spike kernel and the spike angles.");
   this.ncRmax = numeric(this, "Longest spike modelled (px):", 300, 4000, 0, "maxRadius",
      "Upper limit of the spike and halo extent of the brightest star (the extent is measured, this only caps it).");
   this.cxSky = check(this, "Anchor each halo's sky to the ring beyond it", "skyPrior",
      "Holds the sky level under each star's halo to the sky measured just beyond the halo (recommended).");
   this.cxRemoved = check(this, "Also open what was removed", "wantRemoved", "Opens the image that was subtracted (spikes and halos), for inspection.");
   this.gRem = group("removal", "Removal", [this.cbMode.sizer, this.ncStrength, this.cbHalo.sizer, this.ncHaloStrength, this.ncExcess, this.ncStars, this.ncRmax, this.cxSky, this.cxRemoved]);
   // ---- saturated cores
   var cpi = 0, cmi = P.coreMode === "scientific" ? 0 : 1;
   for (var q2 = 0; q2 < DS_CORE_PROFILES.length; ++q2) if (DS_CORE_PROFILES[q2].key === P.coreProfile) cpi = q2;
   this.cxCores = check(this, "Rebuild the saturated cores (last step)", "coreRebuild",
      "Replaces the flat, saturated top of each fitted star by a synthetic star of the chosen profile, centred on the saturated " +
      "plateau, blended into the image around it and given matching noise. Needs the halos fully removed (Halos: full removal, " +
      "strength 1): what is kept of a halo holds the star's own wing, which the rebuilt star would add a second time.");
   this.cbCoreProfile = combo(this, "Profile:", DS_CORE_PROFILES.map(function (p) { return p.name; }), cpi,
      "Moffat: the seeing measured on this image's unsaturated stars (core and near wing). Gaussian: the same FWHM with no " +
      "wing (compact, hard-edged). From the image: the median profile of its brightest isolated unsaturated stars, far wing " +
      "included; with the scientific flux it gives the stars back the wing measured around them.",
      function (i) { P.coreProfile = DS_CORE_PROFILES[i].key; });
   this.cbCoreMode = combo(this, "Flux:", DS_CORE_MODES.map(function (m) { return m.name; }), cmi,
      "Scientific: each star gets the total flux measured from its spikes, its top clipped at the saturation level (the light " +
      "above it is lost, as in the original). Aesthetic: the flux is compressed on a log scale between the measured flux and that " +
      "of a star just reaching saturation, so that brighter stars stay brighter without swelling; the top is rounded.",
      function (i) { P.coreMode = DS_CORE_MODES[i].key; });
   this.ncCoreComp = numeric(this, "Compression (aesthetic):", 0, 1, 2, "coreCompression",
      "Aesthetic flux: 0 keeps the measured flux, 1 makes every saturated star a star just reaching saturation, 0.5 takes " +
      "their geometric mean (a star 100 times brighter than that is rebuilt 10 times brighter).");
   this.gCores = group("cores", "Saturated cores", [this.cxCores, this.cbCoreProfile.sizer, this.cbCoreMode.sizer, this.ncCoreComp]);
   // ---- buttons
   this.btReset = new PushButton(this); this.btReset.text = "Reset";
   this.btReset.onClick = function () { var d = DS_settingsDefaults(); for (var k in d) if (k !== "uiExpanded") P[k] = d[k]; self.resetRequested = true; self.ok(); };
   this.btOK = new PushButton(this); this.btOK.text = "Execute";
   this.btOK.onClick = function () {
      var msg = DS_checkParams(P, self.viewList.currentView);
      if (msg) { (new MessageBox(msg, "Despike", StdIcon_Warning, StdButton_Ok)).execute(); return; }
      if (DS_alreadyDespiked(self.viewList.currentView.window) &&
          (new MessageBox("This image was already processed by Despike (see its HISTORY). Its spikes are partly gone, so a second pass " +
                          "does not fit them meaningfully. Run it anyway?", "Despike", StdIcon_Warning, StdButton_Yes, StdButton_No)).execute() !== StdButton_Yes) return;
      self.ok();
   };
   this.btCancel = new PushButton(this); this.btCancel.text = "Cancel";
   this.btCancel.onClick = function () { self.cancel(); };
   var bs = new HorizontalSizer; bs.spacing = 6; bs.add(this.btReset); bs.addStretch(); bs.add(this.btOK); bs.add(this.btCancel);
   this.updateEnable = updateEnable;
   live = true;
   updateEnable();
   this.sizer = new VerticalSizer; this.sizer.margin = 8; this.sizer.spacing = 6;
   this.sizer.add(this.targetSizer);
   var groups = [this.gHelp, this.gTel, this.gSpider, this.gFilter, this.gRem, this.gCores];
   for (var gi = 0; gi < groups.length; ++gi) { this.sizer.add(groups[gi].bar); this.sizer.add(groups[gi]); }
   this.sizer.addSpacing(4); this.sizer.add(bs);
   this.windowTitle = "Despike " + DS_VERSION;
   this.setExpanded(P.uiExpanded);
   this.adjustToContents();
   this.setMinSize();
}
DS_Dialog.prototype = new Dialog;

function main() {
   console.show();
   var P = DS_settingsDefaults();
   DS_loadSettings(P);
   for (;;) {
      var d = new DS_Dialog(P);
      d.resetRequested = false;
      var accepted = d.execute();
      d.kill();
      if (!accepted) { DS_saveSettings(P); return; }
      if (d.resetRequested) continue;
      DS_saveSettings(P);
      try { console.abortEnabled = true; } catch (e) {}
      try { DS_run(d.viewList.currentView.window, P); }
      catch (e) { if (e.message === "aborted") console.warningln("Despike: aborted."); else console.criticalln("Despike: " + e.message); }
      try { console.abortEnabled = false; } catch (e2) {}
      return;
   }
}

main();
