(function (global) {
  const HEIGHT = 0.42;
  const GOLD = [0.91, 0.7, 0.27];

  const POINT_VS = `
    attribute vec3 aPos;
    attribute vec3 aColor;
    uniform mat4 uMVP;
    uniform float uPointSize;
    varying vec3 vColor;
    void main() {
      vColor = aColor;
      gl_Position = uMVP * vec4(aPos, 1.0);
      gl_PointSize = uPointSize;
    }
  `;
  const POINT_FS = `
    precision mediump float;
    varying vec3 vColor;
    void main() {
      vec2 p = gl_PointCoord * 2.0 - 1.0;
      float d = dot(p, p);
      if (d > 1.0) discard;
      float glow = exp(-d * 1.35);
      gl_FragColor = vec4(vColor * (0.72 + 0.28 * glow), 1.0);
    }
  `;
  const PLANE_VS = `
    attribute vec3 aPos;
    attribute vec2 aUv;
    uniform mat4 uMVP;
    varying vec2 vUv;
    void main() {
      vUv = aUv;
      gl_Position = uMVP * vec4(aPos, 1.0);
    }
  `;
  const PLANE_FS = `
    precision mediump float;
    varying vec2 vUv;
    uniform sampler2D uTex;
    void main() {
      vec4 c = texture2D(uTex, vUv);
      gl_FragColor = vec4(c.rgb * 0.92, 1.0);
    }
  `;

  function compile(gl, type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw new Error(log || "shader compile failed");
    }
    return shader;
  }

  function program(gl, vs, fs) {
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, vs));
    gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(prog) || "program link failed");
    }
    return prog;
  }

  function mat4() {
    return new Float32Array(16);
  }

  function identity(out) {
    out.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    return out;
  }

  function multiply(out, a, b) {
    const r = new Float32Array(16);
    for (let col = 0; col < 4; col += 1) {
      for (let row = 0; row < 4; row += 1) {
        r[col * 4 + row] =
          a[row] * b[col * 4] +
          a[4 + row] * b[col * 4 + 1] +
          a[8 + row] * b[col * 4 + 2] +
          a[12 + row] * b[col * 4 + 3];
      }
    }
    out.set(r);
    return out;
  }

  function perspective(out, fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2);
    const nf = 1 / (near - far);
    out.fill(0);
    out[0] = f / aspect;
    out[5] = f;
    out[10] = (far + near) * nf;
    out[11] = -1;
    out[14] = 2 * far * near * nf;
    return out;
  }

  function lookAt(out, eye, center, up) {
    const zx = eye[0] - center[0];
    const zy = eye[1] - center[1];
    const zz = eye[2] - center[2];
    let len = Math.hypot(zx, zy, zz) || 1;
    const z0 = zx / len;
    const z1 = zy / len;
    const z2 = zz / len;
    let x0 = up[1] * z2 - up[2] * z1;
    let x1 = up[2] * z0 - up[0] * z2;
    let x2 = up[0] * z1 - up[1] * z0;
    len = Math.hypot(x0, x1, x2) || 1;
    x0 /= len;
    x1 /= len;
    x2 /= len;
    const y0 = z1 * x2 - z2 * x1;
    const y1 = z2 * x0 - z0 * x2;
    const y2 = z0 * x1 - z1 * x0;
    out[0] = x0;
    out[1] = y0;
    out[2] = z0;
    out[3] = 0;
    out[4] = x1;
    out[5] = y1;
    out[6] = z1;
    out[7] = 0;
    out[8] = x2;
    out[9] = y2;
    out[10] = z2;
    out[11] = 0;
    out[12] = -(x0 * eye[0] + x1 * eye[1] + x2 * eye[2]);
    out[13] = -(y0 * eye[0] + y1 * eye[1] + y2 * eye[2]);
    out[14] = -(z0 * eye[0] + z1 * eye[1] + z2 * eye[2]);
    out[15] = 1;
    return out;
  }

  function rotateX(out, a, rad) {
    const s = Math.sin(rad);
    const c = Math.cos(rad);
    const rot = identity(mat4());
    rot[5] = c;
    rot[6] = s;
    rot[9] = -s;
    rot[10] = c;
    return multiply(out, a, rot);
  }

  function rotateY(out, a, rad) {
    const s = Math.sin(rad);
    const c = Math.cos(rad);
    const rot = identity(mat4());
    rot[0] = c;
    rot[2] = -s;
    rot[8] = s;
    rot[10] = c;
    return multiply(out, a, rot);
  }

  function normalize3(x, y, z) {
    const len = Math.hypot(x, y, z) || 1;
    return [x / len, y / len, z / len];
  }

  function fromRotation(out, axis, angle) {
    const [x, y, z] = axis;
    const s = Math.sin(angle);
    const c = Math.cos(angle);
    const t = 1 - c;
    identity(out);
    out[0] = t * x * x + c;
    out[1] = t * x * y + z * s;
    out[2] = t * x * z - y * s;
    out[4] = t * x * y - z * s;
    out[5] = t * y * y + c;
    out[6] = t * y * z + x * s;
    out[8] = t * x * z + y * s;
    out[9] = t * y * z - x * s;
    out[10] = t * z * z + c;
    return out;
  }

  function loadImage(url) {
    return new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error("无法加载图像"));
      image.src = url;
    });
  }

  function sampleImage(image, cols, rows) {
    const canvas = document.createElement("canvas");
    canvas.width = cols;
    canvas.height = rows;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(image, 0, 0, cols, rows);
    return ctx.getImageData(0, 0, cols, rows);
  }

  function gridSize(width, height, maxSide) {
    const scale = maxSide / Math.max(width, height, 1);
    const cols = Math.max(2, Math.round(width * Math.min(1, scale)));
    const rows = Math.max(2, Math.round(height * Math.min(1, scale)));
    return { cols, rows };
  }

  function buildMesh(gainData, colorData, cols, rows) {
    const count = cols * rows;
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    const aspect = cols / rows;
    for (let row = 0; row < rows; row += 1) {
      for (let col = 0; col < cols; col += 1) {
        const i = row * cols + col;
        const u = cols === 1 ? 0.5 : col / (cols - 1);
        const v = rows === 1 ? 0.5 : row / (rows - 1);
        const gain = gainData.data[i * 4] / 255;
        const o = i * 3;
        positions[o] = (u - 0.5) * aspect;
        positions[o + 1] = 0.006 + gain * HEIGHT;
        positions[o + 2] = v - 0.5;
        const r = colorData.data[i * 4] / 255;
        const g = colorData.data[i * 4 + 1] / 255;
        const b = colorData.data[i * 4 + 2] / 255;
        colors[o] = r * (0.55 + 0.45 * gain) + GOLD[0] * gain * 0.35;
        colors[o + 1] = g * (0.55 + 0.45 * gain) + GOLD[1] * gain * 0.35;
        colors[o + 2] = b * (0.55 + 0.45 * gain) + GOLD[2] * gain * 0.35;
      }
    }
    const plane = new Float32Array([
      -aspect / 2, 0, -0.5, 0, 1,
      aspect / 2, 0, -0.5, 1, 1,
      -aspect / 2, 0, 0.5, 0, 0,
      aspect / 2, 0, 0.5, 1, 0,
    ]);
    return { positions, colors, plane, count, aspect };
  }

  function createViewer(canvas) {
    const gl = canvas.getContext("webgl", { antialias: true, alpha: false, premultipliedAlpha: false });
    if (!gl) throw new Error("当前浏览器不支持 WebGL");
    const points = program(gl, POINT_VS, POINT_FS);
    const plane = program(gl, PLANE_VS, PLANE_FS);
    const buffers = {
      pos: gl.createBuffer(),
      color: gl.createBuffer(),
      plane: gl.createBuffer(),
    };
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.clearColor(0.035, 0.035, 0.036, 1);

    const state = {
      count: 0,
      aspect: 1,
      model: identity(mat4()),
      distance: 1.85,
      dragging: false,
      lastX: 0,
      lastY: 0,
      raf: 0,
    };

    const proj = mat4();
    const view = mat4();
    const mv = mat4();
    const mvp = mat4();
    const scratch = mat4();

    function resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const width = Math.max(1, Math.floor(canvas.clientWidth * dpr));
      const height = Math.max(1, Math.floor(canvas.clientHeight * dpr));
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      gl.viewport(0, 0, canvas.width, canvas.height);
    }

    function cameraEye() {
      return [0, 0.55 + state.distance * 0.22, state.distance];
    }

    function cameraCenter() {
      return [0, HEIGHT * 0.22, 0];
    }

    function resetModel() {
      identity(state.model);
      rotateY(state.model, state.model, 0.42);
      rotateX(state.model, state.model, -0.55);
    }

    function draw() {
      resize();
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      if (!state.count) return;
      const aspect = canvas.width / canvas.height;
      perspective(proj, Math.PI / 4.6, aspect, 0.05, 40);
      lookAt(view, cameraEye(), cameraCenter(), [0, 1, 0]);
      multiply(mv, view, state.model);
      multiply(mvp, proj, mv);

      gl.useProgram(plane);
      gl.uniformMatrix4fv(gl.getUniformLocation(plane, "uMVP"), false, mvp);
      gl.bindBuffer(gl.ARRAY_BUFFER, buffers.plane);
      const pPos = gl.getAttribLocation(plane, "aPos");
      const pUv = gl.getAttribLocation(plane, "aUv");
      gl.enableVertexAttribArray(pPos);
      gl.vertexAttribPointer(pPos, 3, gl.FLOAT, false, 20, 0);
      gl.enableVertexAttribArray(pUv);
      gl.vertexAttribPointer(pUv, 2, gl.FLOAT, false, 20, 12);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.uniform1i(gl.getUniformLocation(plane, "uTex"), 0);
      gl.depthMask(true);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      gl.useProgram(points);
      gl.uniformMatrix4fv(gl.getUniformLocation(points, "uMVP"), false, mvp);
      const pointSize = Math.max(1.6, Math.min(7.5, (canvas.width / Math.sqrt(state.count)) * 0.55));
      gl.uniform1f(gl.getUniformLocation(points, "uPointSize"), pointSize);
      gl.bindBuffer(gl.ARRAY_BUFFER, buffers.pos);
      const aPos = gl.getAttribLocation(points, "aPos");
      gl.enableVertexAttribArray(aPos);
      gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, buffers.color);
      const aColor = gl.getAttribLocation(points, "aColor");
      gl.enableVertexAttribArray(aColor);
      gl.vertexAttribPointer(aColor, 3, gl.FLOAT, false, 0, 0);
      gl.drawArrays(gl.POINTS, 0, state.count);
    }

    function loop() {
      draw();
      state.raf = requestAnimationFrame(loop);
    }

    function onPointerDown(event) {
      state.dragging = true;
      state.lastX = event.clientX;
      state.lastY = event.clientY;
      try {
        canvas.setPointerCapture(event.pointerId);
      } catch (_err) {
        /* untrusted or unsupported capture */
      }
    }

    function onPointerMove(event) {
      if (!state.dragging) return;
      const dx = event.clientX - state.lastX;
      const dy = event.clientY - state.lastY;
      state.lastX = event.clientX;
      state.lastY = event.clientY;
      const angle = Math.hypot(dx, dy) * 0.007;
      if (angle < 1e-6) return;
      const eye = cameraEye();
      const center = cameraCenter();
      const fwd = normalize3(center[0] - eye[0], center[1] - eye[1], center[2] - eye[2]);
      let rx = fwd[1] * 0 - fwd[2] * 1;
      let ry = fwd[2] * 0 - fwd[0] * 0;
      let rz = fwd[0] * 1 - fwd[1] * 0;
      if (Math.hypot(rx, ry, rz) < 1e-5) {
        rx = 1;
        ry = 0;
        rz = 0;
      }
      const right = normalize3(rx, ry, rz);
      const camUp = normalize3(
        right[1] * fwd[2] - right[2] * fwd[1],
        right[2] * fwd[0] - right[0] * fwd[2],
        right[0] * fwd[1] - right[1] * fwd[0],
      );
      const axis = normalize3(
        right[0] * dy + camUp[0] * dx,
        right[1] * dy + camUp[1] * dx,
        right[2] * dy + camUp[2] * dx,
      );
      fromRotation(scratch, axis, angle);
      multiply(state.model, scratch, state.model);
    }

    function onPointerUp(event) {
      state.dragging = false;
      try {
        if (canvas.hasPointerCapture(event.pointerId)) {
          canvas.releasePointerCapture(event.pointerId);
        }
      } catch (_err) {
        /* ignore */
      }
    }

    function onWheel(event) {
      event.preventDefault();
      state.distance = Math.max(0.7, Math.min(6, state.distance + event.deltaY * 0.0018));
    }

    canvas.addEventListener("pointerdown", onPointerDown);
    canvas.addEventListener("pointermove", onPointerMove);
    canvas.addEventListener("pointerup", onPointerUp);
    canvas.addEventListener("pointercancel", onPointerUp);
    canvas.addEventListener("wheel", onWheel, { passive: false });

    return {
      async load({ gainmapUrl, originalUrl }) {
        const [gainImage, colorImage] = await Promise.all([
          loadImage(gainmapUrl),
          loadImage(originalUrl),
        ]);
        const maxSide = window.innerWidth < 700 ? 112 : 168;
        const { cols, rows } = gridSize(gainImage.naturalWidth, gainImage.naturalHeight, maxSide);
        const gainSample = sampleImage(gainImage, cols, rows);
        const colorSample = sampleImage(colorImage, cols, rows);
        const mesh = buildMesh(gainSample, colorSample, cols, rows);
        gl.bindBuffer(gl.ARRAY_BUFFER, buffers.pos);
        gl.bufferData(gl.ARRAY_BUFFER, mesh.positions, gl.STATIC_DRAW);
        gl.bindBuffer(gl.ARRAY_BUFFER, buffers.color);
        gl.bufferData(gl.ARRAY_BUFFER, mesh.colors, gl.STATIC_DRAW);
        gl.bindBuffer(gl.ARRAY_BUFFER, buffers.plane);
        gl.bufferData(gl.ARRAY_BUFFER, mesh.plane, gl.STATIC_DRAW);
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 1);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, colorImage);
        state.count = mesh.count;
        state.aspect = mesh.aspect;
        resetModel();
        state.distance = 1.85;
      },
      start() {
        cancelAnimationFrame(state.raf);
        loop();
      },
      stop() {
        cancelAnimationFrame(state.raf);
        state.raf = 0;
        state.dragging = false;
      },
      dispose() {
        this.stop();
        canvas.removeEventListener("pointerdown", onPointerDown);
        canvas.removeEventListener("pointermove", onPointerMove);
        canvas.removeEventListener("pointerup", onPointerUp);
        canvas.removeEventListener("pointercancel", onPointerUp);
        canvas.removeEventListener("wheel", onWheel);
      },
    };
  }

  let viewer = null;
  let openItem = null;

  function els() {
    return {
      root: document.getElementById("gmap"),
      canvas: document.getElementById("gmap-canvas"),
      status: document.getElementById("gmap-status"),
      title: document.getElementById("gmap-title"),
    };
  }

  async function openGainMap(item) {
    if (!item || !item.gainmap || !item.originalUrl) {
      throw new Error("没有可预览的 Gain Map");
    }
    const { root, canvas, status, title } = els();
    openItem = item;
    root.hidden = false;
    document.body.classList.add("is-gmap");
    title.textContent = `${item.label} · Gain Map`;
    status.textContent = "正在构建点阵…";
    if (!viewer) viewer = createViewer(canvas);
    viewer.start();
    try {
      await viewer.load({ gainmapUrl: item.gainmap, originalUrl: item.originalUrl });
      if (openItem === item) status.textContent = "拖动旋转 · 高度为 Gain Map 亮度 · 下方原图像素与点阵一一对应";
    } catch (error) {
      status.textContent = error.message || "无法预览 Gain Map";
    }
  }

  function closeGainMap() {
    openItem = null;
    const { root } = els();
    if (viewer) viewer.stop();
    root.hidden = true;
    document.body.classList.remove("is-gmap");
  }

  function bind() {
    const close = document.getElementById("gmap-close");
    const scrim = document.getElementById("gmap-scrim");
    if (close) close.addEventListener("click", closeGainMap);
    if (scrim) scrim.addEventListener("click", closeGainMap);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", bind);
  else bind();

  global.GainMapView = { open: openGainMap, close: closeGainMap };
})(window);
