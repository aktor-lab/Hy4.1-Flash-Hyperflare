// Node 24, built-ins only. Chromium receives an in-memory page with data URLs.
import { accessSync, constants, existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { homedir, tmpdir } from 'node:os'
import { delimiter, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { glass, ribbons } from './glass.mjs'

const assets = fileURLToPath(new URL('../assets/', import.meta.url))
const data = JSON.parse(readFileSync(join(assets, 'banner_data.json'), 'utf8'))
const usage = 'Usage: node scripts/render_banners.mjs [--check] [--hero-mode devices|release-speeds]'
let check = false
let heroMode = 'devices'
let sawHeroMode = false
for (let i = 2; i < process.argv.length; i++) {
  const arg = process.argv[i]
  if (arg === '--check') {
    if (check) throw Error(usage)
    check = true
  } else if (arg === '--hero-mode' || arg.startsWith('--hero-mode=')) {
    if (sawHeroMode) throw Error(usage)
    sawHeroMode = true
    const value = arg === '--hero-mode' ? process.argv[++i] : arg.slice('--hero-mode='.length)
    if (value !== 'devices' && value !== 'release-speeds') throw Error(usage)
    heroMode = value
  } else {
    throw Error(usage)
  }
}

const { social, hero, hero_release_speeds: heroReleaseSpeeds } = data
if (!social || !hero || !heroReleaseSpeeds)
  throw Error('Expected social, hero, and hero_release_speeds in banner_data.json')
if (social.cards.length !== 4 || hero.tiles.length !== 3 || hero.pills.length < 4 || hero.pills.length > 5)
  throw Error('Expected four social cards, three hero tiles and four or five hero pills')
if (heroReleaseSpeeds.tiles.length !== 3 || heroReleaseSpeeds.pills.length < 4 || heroReleaseSpeeds.pills.length > 5)
  throw Error('Expected three release-speeds tiles and four or five pills')

function hasPending(value) {
  if (typeof value === 'string') return value.includes('[PENDING')
  if (Array.isArray(value)) return value.some(hasPending)
  if (value && typeof value === 'object') return Object.values(value).some(hasPending)
  return false
}

if (!check && heroMode === 'release-speeds' && hasPending(heroReleaseSpeeds)) {
  throw Error(
    'Refusing to render --hero-mode release-speeds while assets/banner_data.json hero_release_speeds contains [PENDING] placeholders. Populate final qualified receipts first, or render with --hero-mode devices.'
  )
}

function html(value) {
  if (typeof value !== 'string' || !value.trim()) throw Error('Missing banner copy')
  return value.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
}

function checkReleaseSpeedsCopy(item) {
  if (!hasPending(item)) return item
  const samples = [
    { title: '274.6 tok/s', detail: 'DGX Spark 57.1 tok/s' },
    { title: '1,127 tok/s', detail: 'DGX Spark 383 tok/s' },
    { title: '5,069 tok/s', detail: 'DGX Spark 1,103 tok/s' }
  ]
  return {
    ...item,
    tiles: item.tiles.map((tile, idx) => ({
      ...tile,
      title: tile.title.includes('[PENDING') ? samples[idx].title : tile.title,
      detail: tile.detail.includes('[PENDING') ? samples[idx].detail : tile.detail
    }))
  }
}

const fonts = [
  ['Space',400,'SpaceGrotesk-Regular'], ['Space',500,'SpaceGrotesk-Medium'],
  ['Space',700,'SpaceGrotesk-Bold'], ['Jet','100 800','JetBrainsMono[wght]']
].map(([family,weight,file]) => {
  const bytes = readFileSync(join(assets,'fonts',file+'.ttf')).toString('base64')
  return `@font-face { font-family:${family};font-weight:${weight};src:url(data:font/ttf;base64,${bytes}) }`
}).join('\n')

const logo = `<svg width="26" height="26" viewBox="0 0 418 418">${ribbons.map((d,i)=>
  `<path fill="${['#A6E5FF','#24BBFF','#236BFF','#236BFF'][i]}" d="${d}"/>`).join('')}</svg>`
function renderCopy(kind, item) {
  const body = kind === 'social'
    ? `<aside>${html(item.eyebrow)}</aside>
       <div class="grid">${item.cards.map(c =>
         `<article><strong>${html(c.title)}</strong><span>${html(c.detail)}</span></article>`).join('')}</div>`
    : `<div class="grid">${item.tiles.map(t =>
         `<article><label>${html(t.eyebrow)}</label><strong>${html(t.title)}</strong>
          <span>${html(t.meta)}</span><footer>${html(t.detail)}</footer></article>`).join('')}</div>
       <nav>${item.pills.map(p => `<div>${html(p)}</div>`).join('')}</nav>`
  return `<header><div class="brand">${logo}${html(data.brand)}</div>
          <div class="credit">${html(data.attribution)}</div></header>
    <main class="${kind}">
      <h1>${html(data.title)}</h1>
      <section><h2>${html(item.subtitle)}</h2><b>${html(item.pill)}</b></section>
      ${body}
    </main>`
}

const stylesheet = `
${fonts}
* {box-sizing:border-box; margin:0; white-space:nowrap}
body {font:500 18px Space; color:#f9fbff; width:1280px; height:640px; overflow:hidden;
 background:
 radial-gradient(ellipse 440px 400px at 81% 57%, #489dff 0%, #0c47bf 33%, #071d52 61%, transparent 98%),
 radial-gradient(ellipse 800px 240px at 67% 71%, #0c2771,transparent),
 radial-gradient(ellipse 510px 300px at 26% 48%, #0a1632,transparent),#040712}
.floor {position:absolute; inset:476px -15px -15px;
 filter:blur(7px);
 background:
 radial-gradient(ellipse 340px 45px at 80% 34%, #1685ffc9,transparent 88%),
 radial-gradient(ellipse 660px 275px at 83% -45%,#145bda 0%,#0a276f 49%,#050916 94%);
 mask-image:linear-gradient(to right,transparent 26%,black 75%)}
.floor:before {content:'';position:absolute; inset:-23px -30px auto; height:30px;
 background:radial-gradient(closest-side at 80% 70%,#4cabffce,#0044c885 55%,transparent);
 filter:blur(11px)}
.sculpture,.reflection,.bloom {position:absolute; top:85px; left:780px; width:460px; height:460px}
.sculpture {filter:drop-shadow(0 1px 2px #75caff77)}
.reflection {transform:translateY(410px) scale(1,-.84); filter:blur(7px) saturate(145%); opacity:.66;
 mask-image:linear-gradient(to top,black,transparent 29%)}
.bloom {opacity:.53; filter:blur(19px) saturate(150%)}
.shadow {position:absolute; top:512px; left:806px; width:408px; height:56px;
 background:radial-gradient(closest-side,#000314e8,#01092899 42%,transparent);
 filter:blur(5px)}
.glints {position:absolute; inset:0; background:
  radial-gradient(ellipse 29px 2px at 888px 145px,#f2ffffda,transparent),
  radial-gradient(circle 13px at 888px 145px,#deffffcc,#64e3ff70 32%,transparent),
  radial-gradient(ellipse 16px 1.5px at 1166px 226px,#e6ffffbd,transparent),
  radial-gradient(circle 9px at 1166px 226px,#e1ffffd9,#63ccff88 32%,transparent),
  radial-gradient(circle 11px at 1083px 398px,#faffff8f,#87ffff51 36%,transparent),
  radial-gradient(ellipse 53px 8px at 1017px 523px,#66baff61,transparent),
  radial-gradient(ellipse 354px 17px at 994px 478px,#1e76ff2e,transparent);
 mix-blend-mode:screen}
#grain {position:absolute; inset:0; mix-blend-mode:overlay; opacity:.041}
#copy {position:relative; padding:36px 56px}
header,section,nav,.brand,.credit {display:flex; align-items:center}
header {justify-content:space-between}
header>div,nav>div,article {
 border:1px solid transparent;
 background:
  linear-gradient(173deg,#20375d 0%,#0e203ff5 25%,#09152df7 67%,#0b1936ee) padding-box,
  linear-gradient(159deg,#9acaff,#325899 37%,#1b3770 65%,#3865aa) border-box;
 box-shadow:inset 0 1px 4px #a3d8ff25, 0 10px 24px #02061a32; position:relative;
}
header>div,nav>div {border-radius:40px;height:44px;padding:0 18px}
header>div:after,article:after,nav>div:after {content:'';position:absolute;
 height:1px;left:8%;right:12%;top:-1px;
 background:linear-gradient(90deg,transparent,#ddf7ff 23%,#95ceff75 68%,transparent)}
.brand,aside,label,b,nav {font-family:Jet;font-weight:700}
.brand {gap:11px;color:#d4e5ff;font-size:15px;letter-spacing:.5px;padding-left:13px}
.credit {font-size:18px; letter-spacing:.05px}
main {width:705px}
h1 {font-size:100px;line-height:1.04; letter-spacing:-5px; margin:26px 0 8px -3px;
 background:linear-gradient(#fff 44%,#e0eaff); color:transparent; background-clip:text}
section {gap:16px}
h2 {font-size:32px; letter-spacing:-1.05px; line-height:43px;
 background:linear-gradient(95deg,#fafdff 14%,#96caff); background-clip:text; color:transparent}
b {font-size:15px; line-height:38px; border-radius:24px;
 padding:0 16px; background:linear-gradient(115deg,#0055e9,#217bff 60%,#2451f9);
 border:1px solid #6cc4ff;box-shadow:0 3px 23px #0055e96b,inset 0 1px 2px #bdeaff77}
aside {font-size:14px;letter-spacing:.95px; line-height:20px; margin:28px 0 12px;color:#a6ceff}
aside:before {content:'';display:inline-block;width:8px;height:8px;margin-right:10px;background:#ff4d00; vertical-align:2px}
.grid {display:grid;grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px}
article {border-radius:18px;padding:22px;display:flex;flex-direction:column;justify-content:center;min-width:0;
 background:
  radial-gradient(ellipse 100% 30% at 32% -6%,#6ca8f991,transparent),
  linear-gradient(168deg,#152c51f7,#0b1932f9 52%,#091730ef) padding-box,
  linear-gradient(164deg,#a1ccff 1%,#375c97 33%,#1d3769 70%,#345d95) border-box}
.social article {height:106px;gap:4px}
strong {font-size:28px; letter-spacing:-.8px;line-height:1.15}
span,footer {color:#bcd8ff; font-size:18px;font-weight:400}
.hero .grid {grid-template-columns:repeat(3,minmax(0,1fr)); margin:43px 0 30px}
.hero article {height:166px; padding:0 16px}
label {font-size:12px;letter-spacing:.55px; color:#89c9ff; margin-bottom:11px}
.hero strong {font-size:27px;letter-spacing:-.9px}
.hero span {font-size:14.5px; margin-top:4px; letter-spacing:-.15px}
footer {margin-top:14px;border-top:1px solid #7dacde60;padding-top:10px;font-size:15px;font-weight:500;color:#e3efff}
nav {gap:10px;font-size:15px;color:#e1eeff}
nav>div {line-height:40px;height:42px;padding:0 15px}
`

const pages = check
  ? {
      social: renderCopy('social', social),
      hero_devices: renderCopy('hero', hero),
      hero_release_speeds: renderCopy('hero', checkReleaseSpeedsCopy(heroReleaseSpeeds))
    }
  : {
      social: renderCopy('social', social),
      hero: renderCopy('hero', heroMode === 'release-speeds' ? heroReleaseSpeeds : hero)
    }
const page = `<!doctype html><meta charset="UTF-8">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; font-src data:; img-src data:">
  <style>${stylesheet}</style>
  <div class="floor"></div><div class="shadow"></div>
  <img class="reflection"><img class="bloom"><img class="sculpture"><div class="glints"></div>
  <canvas id="grain" width="1280" height="640"></canvas><div id="copy"></div>`

function paint(image) {
  let seed = 41
  const random = () => (seed = seed * 16807 % 2147483647)/2147483647
  const ctx = document.querySelector('#grain').getContext('2d')
  const grain = ctx.createImageData(1280,640)
  for (let i=0;i<grain.data.length;i+=4) {
    grain.data[i] = grain.data[i+1] = grain.data[i+2] = random()*255
    grain.data[i+3] = 255
  }
  ctx.putImageData(grain,0,0)
  return Promise.all(Array.from(document.images, img => {
    img.src = image
    return img.decode()
  })).then(()=>true)
}

async function layout(contents) {
  document.getElementById('copy').innerHTML = contents
  await Promise.all(['400 16px Space','500 18px Space','700 100px Space','700 15px Jet']
    .map(async spec => { if (!(await document.fonts.load(spec)).length) throw Error(spec) }))
  await document.fonts.ready
  for (const el of document.querySelectorAll('main,header,article,section,h1,h2,b,aside,nav,nav>div,label,strong,span,footer')) {
    const rect = el.getBoundingClientRect()
    if (rect.bottom > 565 || rect.right > (el.closest('main') ? 785 : 1225) ||
        el.scrollWidth > el.clientWidth + 1) throw Error('Overflow: '+el.textContent.trim())
    const art = el.tagName !== 'ARTICLE' && el.closest('article')
    if (art) {
      const box = art.getBoundingClientRect()
      if (rect.right > box.right - 12 || rect.bottom > box.bottom - 8)
        throw Error('Tile overflow: '+el.textContent.trim())
    }
  }
}

function browser() {
  const cache = join(homedir(),'.cache','ms-playwright')
  const builds = existsSync(cache) ? readdirSync(cache) : []
  const candidates = [
    join(cache,'chromium-1260/chrome-linux64/chrome'),
    ...builds.sort().reverse().filter(f=>f.startsWith('chromium')).flatMap(f=>[
      join(cache,f,'chrome-linux64/chrome'),join(cache,f,'chrome-headless-shell-linux64/chrome-headless-shell'),
      join(cache,f,'chrome-linux/headless_shell')]),
    ...process.env.PATH.split(delimiter).flatMap(dir=>['chromium_headless_shell','chromium','google-chrome'].map(b=>join(dir,b)))
  ]
  if (process.env.CHROME_BIN) return process.env.CHROME_BIN
  for (const path of candidates) {
    try { accessSync(path,constants.X_OK); return path } catch {}
  }
  throw Error('Set CHROME_BIN to a local Chromium executable')
}

async function render(sandbox=true) {
  const bin = browser()
  const tmp = mkdtempSync(join(tmpdir(),'hy41-banner-'))
  const child = spawn(bin,[
    ...(sandbox ? [] : ['--no-sandbox']), '--headless=new','--disable-gpu','--disable-software-rasterizer','--disable-dev-shm-usage',
    '--disable-background-networking','--disable-component-update','--disable-default-apps',
    '--no-first-run','--disable-sync','--no-proxy-server','--host-resolver-rules=MAP * ~NOTFOUND',
    '--disable-breakpad','--disable-crash-reporter','--force-color-profile=srgb',
    '--remote-debugging-port=0','--user-data-dir='+tmp,'about:blank'
  ], {stdio:['ignore','ignore','pipe'],cwd:tmp,
    env:{...process.env,HOME:tmp,XDG_CONFIG_HOME:tmp,XDG_CACHE_HOME:tmp,CUDA_VISIBLE_DEVICES:''}})
  let socket
  const timer = setTimeout(()=>child.kill('SIGKILL'),60000)
  try {
    let output = ''
    const ws = await new Promise((resolve,reject)=>{
      child.once('error',reject)
      child.once('exit',()=>reject(Error(output)))
      child.stderr.on('data',buf=>{
        output += buf
        const url = output.match(/DevTools listening on (ws:\/\/[^\s]+)/)
        if (url) resolve(url[1])
      })
    })
    socket = new WebSocket(ws)
    await once(socket,'open')
    let seq = 0, sessionId
    const requests = new Map()
    socket.onclose = () => { for (const [,r] of requests) r.reject(Error('Browser closed')) }
    socket.onmessage = ({data}) => {
      const {id,result,error} = JSON.parse(data)
      if (!id) return
      const {resolve,reject} = requests.get(id)
      requests.delete(id)
      if (error || result.exceptionDetails) reject(Error(error?.message ?? result.exceptionDetails.exception?.description))
      else resolve(result)
    }
    function send(method,params={}) {
      return new Promise((resolve,reject)=>{
        requests.set(++seq,{resolve,reject})
        socket.send(JSON.stringify({id:seq,sessionId,method,params}))
      })
    }
    const {targetId} = await send('Target.createTarget',{url:'about:blank'})
    ;({sessionId} = await send('Target.attachToTarget',{targetId,flatten:true}))
    await send('Emulation.setDeviceMetricsOverride',{width:1280,height:640,deviceScaleFactor:1,mobile:false})
    const run = expression => send('Runtime.evaluate',{expression,awaitPromise:true})
    await run(`document.open();document.write(${JSON.stringify(page)});document.close()`)
    if (!check) await run(`(${paint})((${glass})(${JSON.stringify(ribbons)}))`)
    const images = []
    for (const [mode,contents] of Object.entries(pages)) {
      await run(`(${layout})(${JSON.stringify(contents)})`)
      if (check) continue
      const shot = await send('Page.captureScreenshot',{format:'png'})
      const png = Buffer.from(shot.data,'base64')
      if (png.readUInt32BE(16)!==1280 || png.readUInt32BE(20)!==640) throw Error('Unexpected image size')
      const suffix = mode === 'social' ? 'social_preview' : 'hero_banner'
      const file = mode === 'social' ? 'social-preview.png' : 'preview-banner.png'
      images.push([file,png],['candidates/option_b_astra_max_'+suffix+'.png',png])
    }
    for (const [name,png] of images) writeFileSync(join(assets,name),png)
    console.log(check
      ? 'Validated social, hero (devices), and hero (release-speeds) layouts and local fonts'
      : `Rendered social preview and ${heroMode} hero at 1280x640`)
  } finally {
    clearTimeout(timer)
    socket?.close()
    if (child.exitCode === null && child.signalCode === null && child.pid) {
      child.kill()
      await once(child,'exit')
    }
    rmSync(tmp,{recursive:true,force:true,maxRetries:3})
  }
}
try {
  await render()
} catch (error) {
  // Some Linux hosts restrict user namespaces. Only the local, CSP-locked
  // document above is rendered. Never accept arbitrary URLs or HTML input.
  if (!/No usable sandbox|as root without --no-sandbox/.test(error.message)) throw error
  console.warn('Chromium sandbox unavailable. Rendering the trusted offline page without it.')
  await render(false)
}
