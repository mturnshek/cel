struct Params { width:u32, height:u32, palette:u32, stride:u32, increment:f32, sample_scale:u32, pad1:u32, pad2:u32 }
@group(0) @binding(0) var<storage,read> src:array<u32>;
@group(0) @binding(1) var<storage,read_write> dst:array<u32>;
@group(0) @binding(2) var<uniform> p:Params;
fn rgb(v:u32)->vec3<f32> { return vec3<f32>(f32(v&255u),f32((v>>8u)&255u),f32((v>>16u)&255u)); }
@compute @workgroup_size(64)
fn step(@builtin(global_invocation_id) id:vec3<u32>) {
    let i=id.x;
    if i>=p.width*p.height {return;}
    let x=i%p.width; let y=i/p.width;
    let xp=select(x+1u,0u,x+1u==p.width);
    let xm=select(x-1u,p.width-1u,x==0u);
    let yp=select(y+1u,0u,y+1u==p.height);
    let ym=select(y-1u,p.height-1u,y==0u);
    let sums=((rgb(src[y*p.width+xp])+rgb(src[y*p.width+xm]))+rgb(src[yp*p.width+x]))+rgb(src[ym*p.width+x]);
    var dominant=0u;
    if sums.y>sums.x {dominant=1u;}
    if sums.z>sums[dominant] {dominant=2u;}
    var raw=rgb(src[i]);
    raw[(dominant+2u)%3u]+=p.increment;
    let divisor=(raw.x+raw.y)+raw.z;
    // Refine the hardware quotient before floor: a one-ULP error at an
    // integer boundary otherwise changes a byte and eventually the pattern.
    let numerator=255.0*raw;
    let quotient=numerator/divisor;
    let corrected=quotient+fma(-quotient,vec3(divisor),numerator)/divisor;
    let c=vec3<u32>(clamp(floor(corrected),vec3(0.0),vec3(255.0)));
    dst[i]=c.x|(c.y<<8u)|(c.z<<16u)|0xff000000u;
}
