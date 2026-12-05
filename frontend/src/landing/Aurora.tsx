import { useEffect, useRef } from "react";

// A React Bits-style aurora written against raw WebGL: three colour stops flow
// as ribbons of noise across the top of the hero, and lean toward the pointer.
const VERT = `attribute vec2 p; void main(){ gl_Position = vec4(p, 0.0, 1.0); }`;
const FRAG = `
precision highp float;
uniform vec2 uRes; uniform float uTime; uniform vec2 uMouse; uniform float uAmp;
uniform vec3 c0; uniform vec3 c1; uniform vec3 c2;
vec3 permute(vec3 x){ return mod(((x*34.0)+1.0)*x, 289.0); }
float snoise(vec2 v){
  const vec4 C = vec4(0.211324865405187, 0.366025403784439, -0.577350269189626, 0.024390243902439);
  vec2 i = floor(v + dot(v, C.yy)); vec2 x0 = v - i + dot(i, C.xx);
  vec2 i1 = (x0.x > x0.y) ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
  vec4 x12 = x0.xyxy + C.xxzz; x12.xy -= i1; i = mod(i, 289.0);
  vec3 p = permute(permute(i.y + vec3(0.0, i1.y, 1.0)) + i.x + vec3(0.0, i1.x, 1.0));
  vec3 m = max(0.5 - vec3(dot(x0,x0), dot(x12.xy,x12.xy), dot(x12.zw,x12.zw)), 0.0);
  m = m*m; m = m*m;
  vec3 x = 2.0 * fract(p * C.www) - 1.0; vec3 h = abs(x) - 0.5;
  vec3 ox = floor(x + 0.5); vec3 a0 = x - ox;
  m *= 1.79284291400159 - 0.85373472095314 * (a0*a0 + h*h);
  vec3 g; g.x = a0.x * x0.x + h.x * x0.y; g.yz = a0.yz * x12.xz + h.yz * x12.yw;
  return 130.0 * dot(m, g);
}
void main(){
  vec2 uv = gl_FragCoord.xy / uRes;
  vec3 ramp = uv.x < 0.5 ? mix(c0, c1, uv.x * 2.0) : mix(c1, c2, (uv.x - 0.5) * 2.0);
  float t = uTime * 0.12;
  float lean = (uMouse.x - 0.5) * 0.25;
  float h = snoise(vec2(uv.x * 1.6 + t + lean, t * 0.7)) * 0.5 * uAmp;
  h = exp(h);
  h = (uv.y * 2.0 - h + 0.2);
  float band = 0.6 * h;
  float midPoint = 0.20;
  float a = smoothstep(midPoint - 0.6, midPoint + 0.6, band);
  // keep it a glow along the top edge, never a wash over the text
  a *= smoothstep(0.2, 0.95, uv.y);
  vec3 col = ramp * band;
  // fine grain of moving streaks: the feeling of many requests flowing
  float streak = snoise(vec2(uv.x * 40.0, uv.y * 2.0 - uTime * 0.6));
  col += ramp * 0.06 * smoothstep(0.6, 1.0, streak) * a;
  gl_FragColor = vec4(col * a, a);
}`;

function hex(h: string): [number, number, number] {
  const n = parseInt(h.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

export function Aurora({ stops = ["#0a7f6a", "#6ff0c0", "#2b6cff"], amplitude = 1.1, className = "" }: { stops?: string[]; amplitude?: number; className?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current!;
    const gl = cv.getContext("webgl", { premultipliedAlpha: true, alpha: true, antialias: false });
    if (!gl) return;
    const sh = (type: number, src: string) => { const s = gl.createShader(type)!; gl.shaderSource(s, src); gl.compileShader(s); return s; };
    const pr = gl.createProgram()!;
    gl.attachShader(pr, sh(gl.VERTEX_SHADER, VERT)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, FRAG)); gl.linkProgram(pr); gl.useProgram(pr);
    const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(pr, "p"); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    const U = (n: string) => gl.getUniformLocation(pr, n);
    const [uRes, uTime, uMouse, uAmp] = [U("uRes"), U("uTime"), U("uMouse"), U("uAmp")];
    gl.uniform3fv(U("c0"), hex(stops[0])); gl.uniform3fv(U("c1"), hex(stops[1])); gl.uniform3fv(U("c2"), hex(stops[2]));
    gl.uniform1f(uAmp, amplitude);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    let mx = 0.5, tx = 0.5, raf = 0, visible = true;
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const resize = () => {
      const dpr = Math.min(devicePixelRatio, 1.5);
      cv.width = cv.clientWidth * dpr * 0.5; cv.height = cv.clientHeight * dpr * 0.5; // half-res: soft and cheap
      gl.viewport(0, 0, cv.width, cv.height); gl.uniform2f(uRes, cv.width, cv.height);
    };
    const onMove = (e: PointerEvent) => { tx = e.clientX / innerWidth; };
    const io = new IntersectionObserver(([e]) => { visible = e.isIntersecting; if (visible && !still) loop(performance.now()); });
    const loop = (t: number) => {
      if (!visible) return;
      mx += (tx - mx) * 0.04;
      gl.uniform1f(uTime, still ? 12 : t / 1000); gl.uniform2f(uMouse, mx, 0.5);
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); gl.drawArrays(gl.TRIANGLES, 0, 3);
      if (!still) raf = requestAnimationFrame(loop);
    };
    resize(); addEventListener("resize", resize); addEventListener("pointermove", onMove);
    io.observe(cv); loop(performance.now());
    return () => { cancelAnimationFrame(raf); io.disconnect(); removeEventListener("resize", resize); removeEventListener("pointermove", onMove); };
  }, [stops.join(), amplitude]);
  return <canvas ref={ref} className={`aurora ${className}`} aria-hidden="true" />;
}
