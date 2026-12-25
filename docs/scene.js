// The hero's scene: the map of taste. Every film is a dot, placed by the numbers the ranking model has learned so far. At the start
// they're a ball of noise. Each pass through the log pulls films with the same audience together, until six islands show.
export default function islands(s) {
  const { THREE, live, night, root, tick, label, pick, plain, tilt, INK, lite } = s;
  const D = live.map;
  if (!D) return;
  const { n, frames, tint, near, title, homes, names } = D;
  const S = 3.7;
  const group = new THREE.Group();
  const M = new THREE.Matrix4();
  const Q = new THREE.Quaternion();
  const P = new THREE.Vector3();
  const V = new THREE.Vector3();
  const K = new THREE.Color();
  const grey = new THREE.Color(night ? '#3b4048' : '#cfd3d6');
  root.add(group);
  tilt(0.24);
  const cols = tint.map((c) => {
    const k = new THREE.Color(c);
    return night ? k.lerp(new THREE.Color('#ffffff'), 0.3) : k;
  });
  const dots = plain(
    new THREE.InstancedMesh(
      new THREE.IcosahedronGeometry(1, lite ? 1 : 2),
      new THREE.MeshStandardMaterial({ roughness: 0.35, metalness: 0 }),
      n,
    ),
  );
  dots.frustumCulled = false;
  dots.userData.loose = true;
  group.add(dots);
  const room = plain(new THREE.Mesh(new THREE.BoxGeometry(S * 1.5, S * 1.2, S * 1.2), new THREE.MeshBasicMaterial()));
  room.visible = false;
  group.add(room); // what the camera frames
  const lines = new THREE.BufferGeometry();
  lines.setAttribute('position', new THREE.BufferAttribute(new Float32Array(10 * 6), 3));
  const web = plain(
    new THREE.LineSegments(lines, new THREE.LineBasicMaterial({ color: INK, transparent: true, opacity: 0.55 })),
  );
  web.frustumCulled = false;
  web.userData.loose = true;
  web.visible = false;
  group.add(web);
  const spots = names.map(() => new THREE.Object3D());
  const tags = names.map((t, i) => {
    group.add(spots[i]);
    return label(t, spots[i], { dy: 0 });
  });
  const here = new THREE.Object3D();
  group.add(here);
  const tag = label('', here, { dy: -18, cls: 'big' });
  let u = 0;
  let rest = 0;
  const at = new Float32Array(n * 3);
  const big = new Float32Array(n).fill(1);
  pick(dots, (hit) => {
    live.chosen = live.chosen === hit.instanceId ? null : hit.instanceId;
    live.said?.(live.chosen);
  });
  tick.push((t, dt) => {
    const last = frames.length - 1;
    if (live.restart) {
      u = 0;
      rest = 0;
      live.restart = false;
    }
    if (live.hold === undefined) {
      if (u < last) u = Math.min(last, u + dt * (0.8 + u * 0.32));
      else if ((rest += dt) > 14) {
        u = 0;
        rest = 0;
      }
    } else u += (Math.min(last, live.hold) - u) * Math.min(1, dt * 4);
    const a = Math.min(last, Math.floor(u));
    const b = Math.min(last, a + 1);
    const k = u - a;
    live.at?.(Math.round(u));
    const c = live.chosen ?? null;
    const friends = c === null ? null : new Set([c, ...near[c]]);
    for (let i = 0; i < n * 3; i++) at[i] = (frames[a][i] * (1 - k) + frames[b][i] * k) * S;
    for (let i = 0; i < n; i++) {
      const goal = friends ? (i === c ? 2.1 : friends.has(i) ? 1.45 : 0.62) : 1;
      big[i] += (goal - big[i]) * Math.min(1, dt * 8);
      dots.setMatrixAt(i, M.compose(P.set(at[i * 3], at[i * 3 + 1], at[i * 3 + 2]), Q, V.setScalar(0.062 * big[i])));
      dots.setColorAt(i, friends && !friends.has(i) ? K.copy(cols[i]).lerp(grey, 0.72) : cols[i]);
    }
    dots.instanceMatrix.needsUpdate = dots.instanceColor.needsUpdate = true;
    const show = Math.max(0, Math.min(1, (u - 9) / 8));
    homes.forEach((h, i) => {
      let x = 0;
      let y = 0;
      let z = 0;
      for (const f of h) {
        x += at[f * 3];
        y += at[f * 3 + 1];
        z += at[f * 3 + 2];
      }
      const r = 1.42;
      spots[i].position.set((x / h.length) * r, (y / h.length) * r + 0.25, (z / h.length) * r);
      tags[i].on = show > 0.4 && c === null;
    });
    web.visible = c !== null;
    if (c !== null) {
      const p = lines.attributes.position.array;
      near[c].slice(0, 10).forEach((f, j) => {
        p.set([at[c * 3], at[c * 3 + 1], at[c * 3 + 2], at[f * 3], at[f * 3 + 1], at[f * 3 + 2]], j * 6);
      });
      lines.attributes.position.needsUpdate = true;
      here.position.set(at[c * 3], at[c * 3 + 1], at[c * 3 + 2]);
    }
    tag.on = c !== null;
    if (c !== null) tag.text = title[c];
    group.rotation.y = t * 0.09;
  });
}
