// Generates PWA PNG icons (heart + gradient) without external deps.
const fs = require('fs');
const zlib = require('zlib');

function crc32(buf) {
  let c;
  const table = [];
  for (let n = 0; n < 256; n += 1) {
    c = n;
    for (let k = 0; k < 8; k += 1) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[n] = c >>> 0;
  }
  let crc = 0xffffffff;
  for (let i = 0; i < buf.length; i += 1) crc = table[(crc ^ buf[i]) & 0xff] ^ (crc >>> 8);
  return (crc ^ 0xffffffff) >>> 0;
}

function chunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const body = Buffer.concat([Buffer.from(type, 'ascii'), data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body), 0);
  return Buffer.concat([len, body, crc]);
}

const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

// Heart polygon from the classic parametric curve (y up).
function heartPolygon(steps = 240) {
  const pts = [];
  for (let i = 0; i < steps; i += 1) {
    const t = (i / steps) * Math.PI * 2;
    const x = 16 * Math.pow(Math.sin(t), 3);
    const y = 13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t);
    pts.push([x / 32, y / 32]);
  }
  return pts;
}

function inPolygon(px, py, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i, i += 1) {
    const [xi, yi] = poly[i];
    const [xj, yj] = poly[j];
    if ((yi > py) !== (yj > py) && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

function makeIcon(size, maskable) {
  const raw = Buffer.alloc((size * 4 + 1) * size);
  const center = size / 2;
  const bgOuter = [9, 9, 22];
  const bgMid = [20, 18, 44];
  const bgInner = [43, 35, 82];
  const heartA = [237, 180, 255];
  const heartB = [164, 125, 255];
  const heartC = [134, 231, 238];
  const poly = heartPolygon();
  const hScale = size * (maskable ? 0.46 : 0.56);
  const hy = size * 0.5 + size * 0.04;
  const corner = size * 0.2;

  let offset = 0;
  for (let y = 0; y < size; y += 1) {
    raw[offset] = 0;
    offset += 1;
    for (let x = 0; x < size; x += 1) {
      let alpha = 255;
      if (!maskable) {
        const rx = Math.min(x, size - 1 - x);
        const ry = Math.min(y, size - 1 - y);
        if (rx < corner && ry < corner && Math.hypot(corner - rx, corner - ry) > corner) alpha = 0;
      }
      if (alpha === 0) {
        raw[offset] = 0; raw[offset + 1] = 0; raw[offset + 2] = 0; raw[offset + 3] = 0;
        offset += 4;
        continue;
      }

      const dx = (x - center) / (size * 0.5);
      const dy = (y - center) / (size * 0.5);
      const r = Math.sqrt(dx * dx + dy * dy);
      let col = r < 0.5 ? mix(bgInner, bgMid, r / 0.5) : mix(bgMid, bgOuter, Math.min(1, (r - 0.5) / 0.5));

      const px = (x - center) / hScale;
      const py = -(y - hy) / hScale;
      if (inPolygon(px, py, poly)) {
        const t = Math.max(0, Math.min(1, (px + py + 0.7) / 1.5));
        col = t < 0.5 ? mix(heartA, heartB, t * 2) : mix(heartB, heartC, (t - 0.5) * 2);
      }

      raw[offset] = Math.round(col[0]);
      raw[offset + 1] = Math.round(col[1]);
      raw[offset + 2] = Math.round(col[2]);
      raw[offset + 3] = alpha;
      offset += 4;
    }
  }

  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(size, 0);
  ihdr.writeUInt32BE(size, 4);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const idat = zlib.deflateSync(raw, { level: 9 });
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk('IHDR', ihdr),
    chunk('IDAT', idat),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

fs.writeFileSync('public/icon-512.png', makeIcon(512, false));
fs.writeFileSync('public/icon-192.png', makeIcon(192, false));
fs.writeFileSync('public/icon-maskable-512.png', makeIcon(512, true));
fs.writeFileSync('public/icon-maskable-192.png', makeIcon(192, true));
console.log('icons written');
