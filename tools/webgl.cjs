// Load local synthetic assets through Three.js in an isolated Chromium page.
// Only the explicitly mapped modules and GLBs exist in this page's network.
const { chromium } = require("playwright-core")
const path = require("node:path")
const fs = require("node:fs")
const build = path.dirname(require.resolve("three"))
const modules = new Map([
  ["/three.module.js", path.join(build, "three.module.js")],
  ["/three.core.js", path.join(build, "three.core.js")],
  ["/loaders/GLTFLoader.js", require.resolve("three/addons/loaders/GLTFLoader.js")],
  ["/utils/BufferGeometryUtils.js", require.resolve("three/addons/utils/BufferGeometryUtils.js")],
])
const assets = process.argv.slice(2)
const html = '<script type="importmap">{"imports":{"three":"/three.module.js"}}</script>'

async function measure(index) {
  const T = await import("three")
  const { GLTFLoader } = await import("/loaders/GLTFLoader.js")
  const bytes = await (await fetch("/asset-" + index)).arrayBuffer()
  const start = performance.now()
  const { scene } = await new GLTFLoader().parseAsync(bytes, "")
  const decoded = performance.now()
  const mesh = scene.children[0]
  const mat = mesh.material
  const maps = [mat.map, mat.normalMap, mat.roughnessMap]
  if (!mesh.isMesh || !mat.isMeshStandardMaterial || maps.some(m => !m) ||
      !mat.metalnessMap || mat.map.colorSpace !== T.SRGBColorSpace ||
      mat.normalMap.colorSpace !== T.NoColorSpace || mat.roughnessMap.colorSpace !== T.NoColorSpace) {
    throw new Error("PBR maps or color spaces changed")
  }
  const renderer = new T.WebGLRenderer({ antialias: false, preserveDrawingBuffer: true })
  const gl = renderer.getContext()
  renderer.setSize(128, 128)
  const camera = new T.OrthographicCamera(-.088, .088, .088, -.088, .01, 1)
  camera.position.y = .4
  camera.up.set(0, 0, -1)
  camera.lookAt(0, 0, 0)
  const sun = new T.DirectionalLight(0xffffff, 3)
  sun.position.set(0, 1, -1)
  scene.add(sun)
  const first = performance.now()
  renderer.render(scene, camera)
  const rgba = new Uint8Array(128 * 128 * 4)
  gl.readPixels(0, 0, 128, 128, gl.RGBA, gl.UNSIGNED_BYTE, rgba)
  if (gl.getError() !== gl.NO_ERROR || gl.isContextLost()) throw new Error("WebGL draw failed")
  const drawn = performance.now()
  function patch(x, y) {
    const sum = [0,0,0]
    for (let j=y-3; j<=y+3; j++) for (let i=x-3; i<=x+3; i++)
      for (let k=0; k<3; k++) sum[k] += rgba[((127-j)*128+i)*4+k]
    return sum.map(x => Math.round(x/49))
  }
  // Estimate buffer and RGBA8 mip allocations. WebGL has no portable VRAM counter.
  const geometry = mesh.geometry
  const buffers = [geometry.index, ...Object.values(geometry.attributes)]
  const geomBytes = [...new Set(buffers.map(a => a.array))].reduce((n,a) => n+a.byteLength,0)
  function mipBytes(texture) {
    let {width:w, height:h} = texture.image
    let count = 0
    for (;;) {
      count += 4*w*h
      if (!texture.generateMipmaps || (w===1 && h===1)) return count
      w = Math.max(1,w>>1)
      h = Math.max(1,h>>1)
    }
  }
  const stats = {
    bytes: bytes.byteLength, decode_ms: decoded-start, first_frame_ms: drawn-first,
    geometry_bytes: geomBytes, estimated_texture_bytes: maps.reduce((n,m) => n+mipBytes(m),0),
    triangles: renderer.info.render.triangles,
    bounds_m: new T.Box3().setFromObject(mesh).getSize(new T.Vector3()).toArray(),
    corners: [patch(24,24),patch(104,24),patch(24,104),patch(104,104)],
    lighting: [patch(32,64), patch(96,64)]
  }
  renderer.dispose()
  renderer.forceContextLoss()
  return stats
}

async function main() {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_BIN, headless: true, chromiumSandbox: true,
    args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
  })
  try {
    const page = await browser.newPage()
    await page.route("**/*", async route => {
      const url = new URL(route.request().url())
      if (url.origin !== "https://viewer.invalid") return route.abort()
      const key = url.pathname
      if (key === "/") return route.fulfill({contentType:"text/html",body:html})
      if (modules.has(key)) return route.fulfill({contentType:"text/javascript",path:modules.get(key)})
      const i = assets.findIndex((_, i) => key === "/asset-"+i)
      if (i < 0) return route.abort()
      return route.fulfill({contentType:"model/gltf-binary",body:fs.readFileSync(assets[i])})
    })
    await page.goto("https://viewer.invalid/")
    const results = []
    for (let i=0;i<assets.length;i++) results.push(await page.evaluate(measure,i))
    console.log(JSON.stringify({browser:browser.version(), results}))
  } finally {
    await browser.close()
  }
}
main().catch(err => {console.error(err); process.exitCode=1})
