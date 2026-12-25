// The same circular arcs define the flat mark and each extruded glass piece.
// Coordinates refer to the 418-unit emblem at the start of Tencent's Hy wordmark.
const top = 'M209 0'
const crest = 'A151.8 151.8 0 0 1 273 291.2 A69.6 69.6 0 0 1 174.5 214.7'
const hook = 'A104.5 104.5 0 0 0 209 417.7'
const tail = 'A155.5 155.5 0 0 1 97 156 A43.6 43.6 0 0 0 29 103'
export const ribbons = [
  top + 'A81.2 81.2 0 0 1 228.6 160 A69.6 69.6 0 0 0 174.5 214.7' +
    hook + tail + 'A209 209 0 0 1 209 0Z',
  top + crest + 'A104.5 104.5 0 0 1 209 209 A104.5 104.5 0 0 0 209 0Z',
  top + crest + hook + 'A209 209 0 0 0 209 0Z',
  'M209 417.7' + tail + 'A209 209 0 0 0 209 417.7Z'
]

// Executed in the offline page. Trace the bevel, internal reflections and
// transmitted studio light in software so the scene needs no WebGL or GPU.
export function glass(paths) {
  const size = 460, scale = 2, width = size * scale
  const { abs, max, min, sqrt, exp, sin } = Math
  function canvas(n) {
    const c = document.createElement('canvas')
    c.width = c.height = n
    return c.getContext('2d', { willReadFrequently: true })
  }

  // Seed the signed distance field with the subpixel contour, then sweep
  // nearest points forward and back. The two navy regions form one piece.
  function field(indices) {
    const n = size * 3, raster = canvas(n)
    raster.setTransform(3, 0, 0, 3, 63, 63)
    const xs = new Float32Array(n*n), ys = new Float32Array(n*n)
    const dist = new Float32Array(n*n).fill(Infinity)
    for (const index of indices) {
      const d = paths[index]
      raster.fill(new Path2D(d))
      const p = document.createElementNS('http://www.w3.org/2000/svg', 'path')
      p.setAttribute('d', d)
      const length = p.getTotalLength()
      for (let t = 0; t < length; t += 0.1) {
        const pt = p.getPointAtLength(t)
        const x = pt.x*3 + 62.5, y = pt.y*3 + 62.5, k = Math.round(x) + n*Math.round(y)
        xs[k] = x
        ys[k] = y
        dist[k] = (x-Math.round(x))**2 + (y-Math.round(y))**2
      }
    }
    const mask = raster.getImageData(0, 0, n, n).data
    function relax(k, j, x, y) {
      if (dist[j] >= dist[k]) return
      const dx = x - xs[j], dy = y - ys[j], r = dx*dx + dy*dy
      if (r < dist[k]) {
        dist[k] = r
        xs[k] = xs[j]
        ys[k] = ys[j]
      }
    }
    for (const step of [1,-1]) {
      for (let y = step > 0 ? 1 : n-2; y > 0 && y < n-1; y += step) {
        for (let x = step > 0 ? 1 : n-2; x > 0 && x < n-1; x += step) {
          const i = x + n*y
          relax(i, i-step, x, y)
          relax(i, i-n*step-1, x, y)
          relax(i, i-n*step, x, y)
          relax(i, i-n*step+1, x, y)
        }
      }
    }
    for (let i = 0; i < dist.length; i++) {
      dist[i] = sqrt(dist[i]) / (mask[4*i+3] >= 128 ? -3 : 3)
    }
    return (x,y) => {
      const u = (x + 230)*3 - .5, v = (y + 230)*3 - .5
      const a = Math.floor(u), b = Math.floor(v), fx = u-a, fy = v-b
      if (a < 2 || b < 2 || a >= n-3 || b >= n-3) return 16
      const k = b*n+a
      return (dist[k]*(1-fx) + dist[k+1]*fx)*(1-fy) + (dist[k+n]*(1-fx) + dist[k+n+1]*fx)*fy
    }
  }

  const fields = [field([0]),field([1]),field([2,3])]
  const lifts = [9, 5, -4]
  function surface(id,x,y,z) {
    const d = fields[id](x,y) + 1.25
    const front = 38 + lifts[id] - .00056*(x*x+y*y) + .043*y + 6*(1-exp(.026*min(0,d))) + [x*.07, -.11*y, .015*x][id]
    const h = max(z-front, -z-34)
    // A wide chamfer with rounded transitions into the polished faces.
    const facet = (d+h+13)*.7071
    const face = max(h,d)
    return max(face,facet) + max(0, 4-abs(face-facet))**2/16
  }
  function normal(id,x,y,z) {
    const e = 1.55
    const a = surface(id,x+e,y,z)-surface(id,x-e,y,z)
    const b = surface(id,x,y+e,z)-surface(id,x,y-e,z)
    const c = surface(id,x,y,z+e)-surface(id,x,y,z-e)
    const length = sqrt(a*a+b*b+c*c) || 1
    return [a/length,b/length,c/length]
  }

  // HDR strip lights and softboxes. The rear cyc is visible through glass.
  function strip(v, w, softness) {
    return min(1,max(0,(w-abs(v))/softness + .5))
  }
  function studio(x,y,z,u,v,w) {
    const a = u + x*.00165, b = v + y*.00165
    const edge = a + .48*b, sky = b - .28*a
    const key = strip(sky+.54,.135,.13)*max(0,1.1-abs(a+.25))
    const line = strip(sky+.72,.014,.025) + .6*strip(sky+.78,.006,.012)
    const side = strip(edge-.86,.09,.13) + strip(edge+.8,.036,.035)
    const soft = .24 + .6*max(0,-b) + .42*max(0,a)
    const rim = strip(b-.76,.047,.05) + strip(edge-.69,.012,.014)
    const stripe = strip(.9*a-.56*b+.48,.028,.052)*max(0,.8-b)
    const white = 6*key*key + 4*line + 4*side*side + 2.4*rim + 5*stripe
    const back = w < 0 ? 1 : .09
    const arc = exp(-24*(sky-.26)**2)
    return [
      white*.88 + back*(.11 + .16*arc),
      white*1.1 + back*(soft*.67+arc),
      white*1.35 + back*(soft*1.7+.8*arc) + .32
    ]
  }
  const absorption = [[.031,.009,.002],[.066,.018,.005],[.11,.061,.019]]
  const hue = [[.043,.54,1],[.004,.27,1],[.003,.033,.46]]
  function trace(x,y) {
    let u = .23, v = .114, w = -sqrt(1-u*u-v*v)
    let z = 66, id = 0
    x += z*u/w
    y += z*v/w
    for (let step=0; ; step++) {
      if (z < -34 || step > 92) return null
      const a = surface(0,x,y,z), b = surface(1,x,y,z), c = surface(2,x,y,z)
      const d = min(a,b,c)
      if (d < .045) {
        id = d === a ? 0 : d === b ? 1 : 2
        break
      }
      x += u*d*.9
      y += v*d*.9
      z += w*d*.9
    }
    const base = hue[id], tint = absorption[id], rgb = [0,0,0], power = [1,1,1]
    for (let bounce=0; bounce<8; bounce++) {
      const [nx,ny,nz] = normal(id,x,y,z)
      const dot = nx*u + ny*v + nz*w
      const ru = u-2*dot*nx, rv = v-2*dot*ny, rw = w-2*dot*nz
      const ratio = bounce ? 1.52 : 1/1.52
      const t = 1 - ratio*ratio*(1-dot*dot)
      const fresnel = t <= 0 ? 1 : .043 + .957*(1-abs(dot))**5
      const k = (bounce ? 1 : -1)*sqrt(max(0,t)) - ratio*dot
      const tu = ratio*u+k*nx, tv = ratio*v+k*ny, tw = ratio*w+k*nz
      if (!bounce) {
        const light = studio(x,y,z,ru,rv,rw)
        const rim = (1-abs(dot))**3
        const caustic = .23 + .20*sin(.027*x + .018*y + id*2)
        const bevel = exp(-.014*(fields[id](x,y)+7)**2)
        const glint = exp(-.0038*(x-122 + .44*y)**2)+exp(-.005*(x+122 - .45*y)**2)
        const band = .24*bevel + .13*rim + .19*exp(-.5*(fields[id](x,y)+11)**2)
        for(let i=0;i<3;i++) {
          rgb[i] = light[i]*fresnel*2.15 + base[i]*(caustic + 1.4*rim) +
            band*(.15+glint*3)*[.29,1,1.9][i]
          power[i] *= 1-fresnel
        }
        u=tu; v=tv; w=tw
      } else {
        const light = studio(x,y,z,tu,tv,tw)
        for(let i=0;i<3;i++) {
          rgb[i] += power[i]*(1-fresnel)*light[i]
          power[i] *= fresnel
        }
        u=ru; v=rv; w=rw
        if (power[2] < .02) break
      }
      let length = .32
      for (let j=0; j<65; j++) {
        const d = -surface(id,x+length*u,y+length*v,z+length*w)
        if (d < .05) break
        length += d*.91
      }
      x+=length*u; y+=length*v; z+=length*w
      for (let i=0;i<3;i++) power[i] *= exp(-length*tint[i])
    }
    // A little diffuse transmission softens total internal reflection.
    for (let i=0;i<3;i++) rgb[i] += power[i]*base[i]*.32
    return rgb
  }

  const ctx = canvas(width), pixels = ctx.createImageData(width,width)
  for (let y=0;y<width;y++) for (let x=0;x<width;x++) {
    const rgb = trace((x+.5)/scale-230,(y+.5)/scale-230)
    if (!rgb) continue
    const p = (y*width+x)*4
    for (let i=0;i<3;i++) pixels.data[p+i] = 255*(1-exp(-rgb[i]*1.32))**.68
    pixels.data[p+3] = 255
  }
  // Median filter isolated fireflies without blurring the silhouette.
  const source = pixels.data.slice()
  const neighbors = new Uint8Array(9)
  for (let p = width*4; p < source.length-width*4; p+=4) {
    if (!source[p+3]) continue
    for (let c=0;c<3;c++) {
      let j=0
      for (let dy=-1; dy<=1; dy++) for (let dx=-1; dx<=1; dx++) {
        const q = p+4*(dy*width+dx)
        neighbors[j++] = source[q+3] ? source[q+c] : source[p+c]
      }
      pixels.data[p+c] = neighbors.sort()[4]
    }
  }
  ctx.putImageData(pixels,0,0)
  return ctx.canvas.toDataURL()
}
