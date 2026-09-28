struct Params { width:u32, height:u32, palette:u32, stride:u32, increment:f32, sample_scale:u32, pad1:u32, pad2:u32 }
@group(0) @binding(0) var<storage,read> cells:array<u32>;
@group(0) @binding(1) var<uniform> p:Params;
@vertex fn vertex(@builtin(vertex_index) i:u32)->@builtin(position) vec4<f32> {
    let positions=array<vec2<f32>,3>(vec2(-1.0,-1.0),vec2(3.0,-1.0),vec2(-1.0,3.0));
    return vec4(positions[i],0.0,1.0);
}
@fragment fn fragment(@builtin(position) position:vec4<f32>)->@location(0) vec4<f32> {
    let x=u32(position.x)/p.sample_scale*p.stride;
    let y=u32(position.y)/p.sample_scale*p.stride;
    let v=cells[y*p.width+x];
    var c=vec3<f32>(f32(v&255u),f32((v>>8u)&255u),f32((v>>16u)&255u));
    switch p.palette {
        case 1u: {c=vec3(0.0,c.y/10.0,c.z);}
        case 2u: {c=vec3(c.x,2.0*c.x/3.0,2.0*c.x/10.0);}
        case 3u: {c=vec3(c.x,2.5*c.x/4.0,3.0*c.x/4.0);}
        default: {}
    }
    return vec4(floor(c+vec3(0.5))/255.0,1.0);
}
