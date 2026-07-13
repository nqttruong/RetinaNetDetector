"""
export_lung_mesh.py
Export lung mask → .obj mesh + nodule JSON → dùng cho 3D viewer

Usage:
    python export_lung_mesh.py \
        --mhd  /tmp/scan.mhd \
        --det_ckpt output/checkpoints/retinanet_best.pth \
        --cls_ckpt output/checkpoints/cls_best.pth \
        --out_dir  output/vis/3d
"""

import argparse
import os
import json
import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from skimage import measure

import config as cfg
from preprocess import load_mhd, resample_image, clip_and_normalize, voxel_to_world
from lung_segmentation import segment_lung_mask


# ─── Lung mesh export ────────────────────────────────────────────────────────

def export_lung_mesh(mask_zyx: np.ndarray, out_path: str, step_size: int = 4):
    """
    mask_zyx : lung binary mask [Z,Y,X]
    step_size: marching cubes step (4 = fast, 2 = smoother but slower)
    """
    print("Running marching cubes ...")
    verts, faces, normals, _ = measure.marching_cubes(
        mask_zyx, level=0.5, step_size=step_size, allow_degenerate=False
    )
    # verts are in [Z,Y,X] order → convert to [X,Y,Z] for Three.js
    verts_xyz = verts[:, [2, 1, 0]]  # swap to x,y,z

    print(f"  Verts: {len(verts_xyz):,}  Faces: {len(faces):,}")

    with open(out_path, "w") as f:
        for v in verts_xyz:
            f.write(f"v {v[0]:.2f} {v[1]:.2f} {v[2]:.2f}\n")
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")

    size_kb = os.path.getsize(out_path) / 1024
    print(f"  Saved: {out_path}  ({size_kb:.0f} KB)")
    return verts_xyz, faces


# ─── Inference (detect + classify) ───────────────────────────────────────────

def run_full_inference(mhd_path, det_ckpt, cls_ckpt, device):
    from train_detection import build_retinanet
    from train_classifier import NoduleRiskCNN, crop_from_detections

    # Load models
    detector = build_retinanet(device)
    state    = torch.load(det_ckpt, map_location=device)
    detector.network.load_state_dict(state["model"] if "model" in state else state)
    detector.eval()

    classifier = NoduleRiskCNN(num_classes=2).to(device)
    classifier.load_state_dict(torch.load(cls_ckpt, map_location=device))
    classifier.eval()

    # Preprocess
    sitk_img = resample_image(load_mhd(mhd_path), cfg.TARGET_SPACING)
    origin   = np.array(sitk_img.GetOrigin())
    spacing  = np.array(sitk_img.GetSpacing())
    vol_zyx  = clip_and_normalize(sitk.GetArrayFromImage(sitk_img))
    Z, Y, X  = vol_zyx.shape
    print(f"Volume: {vol_zyx.shape} (ZYX)")

    # Lung mask
    print("Segmenting lung ...")
    lung_mask = segment_lung_mask(vol_zyx)

    # Sliding window detection
    pX, pY, pZ = cfg.DET_PATCH_SIZE
    pX=min(pX,X); pY=min(pY,Y); pZ=min(pZ,Z)
    sx, sy, sz = pX//2, pY//2, pZ//2

    xs = list(range(0, max(X-pX,0)+1, sx)) or [0]
    ys = list(range(0, max(Y-pY,0)+1, sy)) or [0]
    zs = list(range(0, max(Z-pZ,0)+1, sz)) or [0]
    print(f"Sliding window: {len(xs)*len(ys)*len(zs)} patches ...")

    all_boxes, all_scores = [], []
    with torch.no_grad():
        for ox in xs:
            for oy in ys:
                for oz in zs:
                    if lung_mask[oz:oz+pZ, oy:oy+pY, ox:ox+pX].mean() < 0.1:
                        continue
                    patch = vol_zyx[oz:oz+pZ, oy:oy+pY, ox:ox+pX]
                    if patch.shape != (pZ,pY,pX):
                        pad=np.zeros((pZ,pY,pX),dtype=np.float32)
                        pad[:patch.shape[0],:patch.shape[1],:patch.shape[2]]=patch; patch=pad
                    t = torch.from_numpy(patch).float().permute(2,1,0).unsqueeze(0).unsqueeze(0).to(device)
                    pred = detector([t[0]])
                    pb = pred[0].get("box", torch.zeros(0,6)).cpu().numpy()
                    ps = pred[0].get("label_scores", torch.zeros(0)).cpu().numpy()
                    for b,s in zip(pb,ps):
                        if s < cfg.DET_SCORE_THR: continue
                        all_boxes.append([b[0]+ox,b[1]+oy,b[2]+oz,b[3]+ox,b[4]+oy,b[5]+oz])
                        all_scores.append(float(s))

    # NMS
    if all_boxes:
        from train_detection import _iou3d
        boxes_t  = torch.tensor(all_boxes,  dtype=torch.float32)
        scores_t = torch.tensor(all_scores, dtype=torch.float32)
        order = scores_t.argsort(descending=True)
        keep  = []
        while order.numel() > 0:
            i = order[0].item(); keep.append(i)
            if order.numel()==1: break
            rest = order[1:]
            ious = torch.tensor([_iou3d(boxes_t[i].tolist(), boxes_t[j].tolist()) for j in rest])
            order = rest[ious <= cfg.DET_NMS_THR]
        all_boxes  = boxes_t[keep].numpy().tolist()
        all_scores = [all_scores[k] for k in keep]

    # Filter by lung mask
    filtered_b, filtered_s = [], []
    for b, s in zip(all_boxes, all_scores):
        cx=int((b[0]+b[3])/2); cy=int((b[1]+b[4])/2); cz=int((b[2]+b[5])/2)
        cx=np.clip(cx,0,X-1); cy=np.clip(cy,0,Y-1); cz=np.clip(cz,0,Z-1)
        if lung_mask[cz,cy,cx] > 0:
            filtered_b.append(b); filtered_s.append(s)
    print(f"After lung mask: {len(filtered_b)} candidates")

    if not filtered_b:
        return vol_zyx, lung_mask, [], origin, spacing

    # Classify
    patches = crop_from_detections(vol_zyx, filtered_b, cfg.PATCH_SIZE)
    results = []
    with torch.no_grad():
        for box, patch, score in zip(filtered_b, patches, filtered_s):
            t = torch.from_numpy(patch.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
            logit = classifier(t)
            risk  = F.softmax(logit, dim=1)[0,1].item()
            ctr   = np.array([(box[0]+box[3])/2, (box[1]+box[4])/2, (box[2]+box[5])/2])
            world = voxel_to_world(ctr, origin, spacing)
            diam  = ((box[3]-box[0])+(box[4]-box[1])+(box[5]-box[2]))/3
            results.append({
                "center_vox":   ctr.tolist(),
                "center_world": world.tolist(),
                "diameter_mm":  round(diam, 2),
                "det_score":    round(float(score), 4),
                "risk_score":   round(risk, 4),
                "risk_label":   "malignant" if risk >= 0.5 else "benign",
            })

    results.sort(key=lambda r: -r["risk_score"])
    return vol_zyx, lung_mask, results[:20], origin, spacing


# ─── HTML 3D viewer generator ─────────────────────────────────────────────────

def generate_3d_viewer(obj_path: str, nodules: list, out_html: str):
    """
    Tạo standalone HTML file với Three.js 3D viewer.
    Lung mesh load từ .obj file (inline hoặc fetch).
    """

    # Inline OBJ content vào HTML để không cần server
    with open(obj_path) as f:
        obj_content = f.read()

    # Chỉ giữ 50% vertices để giảm kích thước (simplify)
    lines = obj_content.split('\n')
    v_lines = [l for l in lines if l.startswith('v ')]
    f_lines = [l for l in lines if l.startswith('f ')]
    print(f"OBJ: {len(v_lines)} verts, {len(f_lines)} faces")

    nodules_js = json.dumps(nodules)

    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Lung Nodule 3D Viewer</title>
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ font-family: system-ui, sans-serif; background: #0d1117; color: #e6edf3; display: flex; height: 100vh; overflow: hidden; }}
#viewport {{ flex: 1; position: relative; }}
#c {{ width: 100%; height: 100%; display: block; }}
#hint {{ position: absolute; bottom: 12px; left: 50%; transform: translateX(-50%);
         font-size: 11px; color: #ffffff44; pointer-events: none; white-space: nowrap; }}
#sidebar {{ width: 280px; background: #161b22; border-left: 1px solid #30363d;
            display: flex; flex-direction: column; overflow: hidden; }}
#sidebar-title {{ padding: 14px 16px; font-size: 14px; font-weight: 500;
                  border-bottom: 1px solid #30363d; background: #0d1117; }}
#stats {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; padding: 12px; }}
.stat {{ background: #0d1117; border-radius: 8px; padding: 10px 12px; }}
.stat-label {{ font-size: 10px; color: #8b949e; margin-bottom: 2px; }}
.stat-val {{ font-size: 22px; font-weight: 600; }}
#nlist {{ flex: 1; overflow-y: auto; padding: 0 8px 8px; }}
.ncard {{ padding: 8px 10px; border-radius: 8px; border: 1px solid #30363d;
          margin-bottom: 6px; cursor: pointer; transition: background 0.1s; }}
.ncard:hover {{ background: #21262d; }}
.ncard.active {{ border-color: #58a6ff; background: #1f6feb22; }}
.ncard-top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; }}
.ncard-id {{ font-size: 12px; font-weight: 500; }}
.badge {{ font-size: 10px; padding: 2px 7px; border-radius: 4px; font-weight: 500; }}
.badge-H {{ background: #E24B4A33; color: #ff7b72; }}
.badge-M {{ background: #EF9F2733; color: #e3b341; }}
.badge-L {{ background: #63992233; color: #7ee787; }}
.bar-wrap {{ height: 3px; background: #30363d; border-radius: 2px; overflow: hidden; margin-bottom: 4px; }}
.bar {{ height: 100%; border-radius: 2px; }}
.ncard-info {{ font-size: 10px; color: #8b949e; }}
#detail {{ padding: 12px; border-top: 1px solid #30363d; }}
.detail-title {{ font-size: 12px; font-weight: 500; margin-bottom: 8px; }}
.drow {{ display: flex; justify-content: space-between; font-size: 11px; padding: 3px 0;
         border-bottom: 1px solid #21262d; }}
.drow:last-child {{ border: none; }}
.dkey {{ color: #8b949e; }}
.dval {{ font-weight: 500; }}
.legend {{ display: flex; gap: 12px; padding: 8px 12px; font-size: 10px; color: #8b949e;
           border-bottom: 1px solid #30363d; }}
.ldot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 4px; }}
</style>
</head>
<body>

<div id="viewport">
  <canvas id="c"></canvas>
  <div id="hint">drag to rotate · scroll to zoom · click nodule to inspect</div>
</div>

<div id="sidebar">
  <div id="sidebar-title">Lung Nodule 3D Viewer</div>
  <div id="stats">
    <div class="stat"><div class="stat-label">candidates</div><div class="stat-val" id="s-total">0</div></div>
    <div class="stat"><div class="stat-label">high risk</div><div class="stat-val" style="color:#ff7b72" id="s-high">0</div></div>
  </div>
  <div class="legend">
    <span><span class="ldot" style="background:#E24B4A"></span>high ≥0.7</span>
    <span><span class="ldot" style="background:#EF9F27"></span>med ≥0.4</span>
    <span><span class="ldot" style="background:#639922"></span>low</span>
  </div>
  <div id="nlist"></div>
  <div id="detail"><div class="detail-title" style="color:#8b949e">click a nodule to inspect</div></div>
</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
const NODULES = {nodules_js};
const OBJ_SRC = `{obj_content}`;

function riskColor(r){{ return r>=0.7?0xE24B4A:r>=0.4?0xEF9F27:0x639922; }}
function riskLabel(r){{ return r>=0.7?['HIGH','badge-H']:r>=0.4?['MED','badge-M']:['LOW','badge-L']; }}
function barCol(r){{  return r>=0.7?'#E24B4A':r>=0.4?'#EF9F27':'#639922'; }}

const canvas = document.getElementById('c');
const renderer = new THREE.WebGLRenderer({{canvas, antialias:true}});
renderer.setPixelRatio(devicePixelRatio);
renderer.setClearColor(0x0a0a12, 1);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 2000);

scene.add(new THREE.AmbientLight(0xffffff, 0.5));
const dir = new THREE.DirectionalLight(0xffffff, 0.8);
dir.position.set(1,2,3); scene.add(dir);

// Parse OBJ
function parseOBJ(src){{
  const verts=[], faces=[];
  for(const line of src.split('\\n')){{
    const p=line.trim().split(/\\s+/);
    if(p[0]==='v')  verts.push([+p[1],+p[2],+p[3]]);
    if(p[0]==='f')  faces.push([+p[1]-1,+p[2]-1,+p[3]-1]);
  }}
  return {{verts,faces}};
}}

const {{verts,faces}} = parseOBJ(OBJ_SRC);
const positions = new Float32Array(faces.length*9);
let idx=0;
for(const [a,b,c] of faces){{
  for(const vi of [a,b,c]){{
    positions[idx++]=verts[vi][0];
    positions[idx++]=verts[vi][1];
    positions[idx++]=verts[vi][2];
  }}
}}
const geo = new THREE.BufferGeometry();
geo.setAttribute('position', new THREE.BufferAttribute(positions,3));
geo.computeVertexNormals();

// Center the mesh
geo.computeBoundingBox();
const center = new THREE.Vector3();
geo.boundingBox.getCenter(center);
geo.translate(-center.x,-center.y,-center.z);

const lungMat = new THREE.MeshPhongMaterial({{
  color:0x378ADD, transparent:true, opacity:0.12,
  side:THREE.DoubleSide, wireframe:false
}});
const lungMesh = new THREE.Mesh(geo, lungMat);
scene.add(lungMesh);

// Wireframe overlay
const wfMat = new THREE.MeshBasicMaterial({{color:0x378ADD,wireframe:true,transparent:true,opacity:0.06}});
scene.add(new THREE.Mesh(geo.clone(), wfMat));

// Scale factor: nodule world coords → scene coords
const boxSize = new THREE.Vector3();
geo.boundingBox.getSize(boxSize);

// Compute center of voxel space (the OBJ is in voxel coords [0..X], [0..Y], [0..Z])
// Nodules are in voxel coords (center_vox = [x,y,z])
const spheres = [];
NODULES.forEach((n,i)=>{{
  const [vx,vy,vz] = n.center_vox;   // voxel xyz
  // OBJ verts are in [X,Y,Z] order, same as center_vox
  const sx = vx - center.x;
  const sy = vy - center.y;
  const sz = vz - center.z;
  const r = Math.max(n.diameter_mm * 0.4, 2);
  const sg = new THREE.SphereGeometry(r,16,12);
  const sm = new THREE.MeshPhongMaterial({{color:riskColor(n.risk_score),transparent:true,opacity:0.9}});
  const mesh = new THREE.Mesh(sg,sm);
  mesh.position.set(sx,sy,sz);
  mesh.userData = {{...n, idx:i+1}};
  scene.add(mesh);
  spheres.push(mesh);
}});

// Camera initial position
const maxDim = Math.max(boxSize.x,boxSize.y,boxSize.z);
let zoom = maxDim * 1.8;
camera.position.set(0,0,zoom);

function resize(){{
  const vp = document.getElementById('viewport');
  const W=vp.clientWidth, H=vp.clientHeight;
  renderer.setSize(W,H);
  camera.aspect=W/H;
  camera.updateProjectionMatrix();
}}
resize();
window.addEventListener('resize',resize);

let rotX=0.3,rotY=0.5,drag=false,lx=0,ly=0;
canvas.addEventListener('mousedown',e=>{{drag=true;lx=e.clientX;ly=e.clientY;}});
canvas.addEventListener('mousemove',e=>{{
  if(!drag)return;
  rotY+=(e.clientX-lx)*0.006; rotX+=(e.clientY-ly)*0.006;
  lx=e.clientX; ly=e.clientY;
}});
canvas.addEventListener('mouseup',()=>drag=false);
canvas.addEventListener('mouseleave',()=>drag=false);
canvas.addEventListener('wheel',e=>{{
  zoom=Math.max(maxDim*0.3,Math.min(maxDim*4,zoom+e.deltaY*0.3));
  e.preventDefault();
}},{{passive:false}});

const ray=new THREE.Raycaster();
canvas.addEventListener('click',e=>{{
  const rect=canvas.getBoundingClientRect();
  const mouse=new THREE.Vector2(
    ((e.clientX-rect.left)/rect.width)*2-1,
    -((e.clientY-rect.top)/rect.height)*2+1
  );
  ray.setFromCamera(mouse,camera);
  const hits=ray.intersectObjects(spheres);
  if(hits.length) selectNodule(hits[0].object.userData.idx);
}});

let selId=null;
function selectNodule(id){{
  selId=id;
  spheres.forEach(s=>{{
    const mine=s.userData.idx===id;
    s.material.opacity=mine?1.0:0.45;
    s.scale.setScalar(mine?1.5:1.0);
  }});
  document.querySelectorAll('.ncard').forEach(el=>el.classList.toggle('active',+el.dataset.id===id));
  const n=NODULES[id-1];
  if(!n)return;
  const [lbl]=riskLabel(n.risk_score);
  document.getElementById('detail').innerHTML=`
    <div class="detail-title">nodule #${{id}} — ${{lbl}}</div>
    <div class="drow"><span class="dkey">risk score</span><span class="dval">${{(n.risk_score*100).toFixed(1)}}%</span></div>
    <div class="drow"><span class="dkey">det score</span><span class="dval">${{n.det_score.toFixed(3)}}</span></div>
    <div class="drow"><span class="dkey">diameter</span><span class="dval">${{n.diameter_mm}} mm</span></div>
    <div class="drow"><span class="dkey">risk</span><span class="dval">${{n.risk_label}}</span></div>
    <div class="drow"><span class="dkey">vox (x,y,z)</span><span class="dval">${{n.center_vox.map(v=>v.toFixed(0)).join(', ')}}</span></div>
    <div class="drow"><span class="dkey">world (mm)</span><span class="dval">${{n.center_world.map(v=>v.toFixed(1)).join(', ')}}</span></div>
  `;
  document.querySelector(`.ncard[data-id="${{id}}"]`)?.scrollIntoView({{block:'nearest'}});
}}

(function animate(){{
  requestAnimationFrame(animate);
  const r=new THREE.Euler(rotX,rotY,0,'YXZ');
  const q=new THREE.Quaternion().setFromEuler(r);
  camera.position.set(0,0,zoom).applyQuaternion(q);
  camera.lookAt(0,0,0);
  renderer.render(scene,camera);
}})();

const nl=document.getElementById('nlist');
NODULES.forEach((n,i)=>{{
  const id=i+1;
  const [lbl,cls]=riskLabel(n.risk_score);
  const d=document.createElement('div');
  d.className='ncard'; d.dataset.id=id;
  d.innerHTML=`
    <div class="ncard-top">
      <span class="ncard-id">#${{id}} &nbsp;${{n.diameter_mm}}mm</span>
      <span class="badge ${{cls}}">${{lbl}} ${{(n.risk_score*100).toFixed(0)}}%</span>
    </div>
    <div class="bar-wrap"><div class="bar" style="width:${{n.risk_score*100}}%;background:${{barCol(n.risk_score)}}"></div></div>
    <div class="ncard-info">det ${{n.det_score.toFixed(3)}} · ${{n.risk_label}}</div>
  `;
  d.addEventListener('click',()=>selectNodule(id));
  nl.appendChild(d);
}});

document.getElementById('s-total').textContent=NODULES.length;
document.getElementById('s-high').textContent=NODULES.filter(n=>n.risk_score>=0.7).length;
if(NODULES.length>0) selectNodule(1);
</script>
</body>
</html>"""

    with open(out_html, "w") as f:
        f.write(html)
    size_kb = os.path.getsize(out_html) / 1024
    print(f"HTML viewer: {out_html}  ({size_kb:.0f} KB)")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 1. Inference
    print("\n=== Stage 1: Inference ===")
    vol_zyx, lung_mask, results, origin, spacing = run_full_inference(
        args.mhd, args.det_ckpt, args.cls_ckpt, device
    )

    # 2. Save nodule results
    json_path = os.path.join(args.out_dir, "nodules.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Nodules JSON: {json_path}")

    print(f"\nTop 5 nodules:")
    for i, r in enumerate(results[:5], 1):
        print(f"  #{i} risk={r['risk_score']:.3f} ({r['risk_label']}) diam={r['diameter_mm']}mm")

    # 3. Export lung mesh
    print("\n=== Stage 2: Lung mesh ===")
    obj_path = os.path.join(args.out_dir, "lung_mesh.obj")
    export_lung_mesh(lung_mask, obj_path, step_size=args.step_size)

    # 4. Generate HTML viewer
    print("\n=== Stage 3: HTML viewer ===")
    html_path = os.path.join(args.out_dir, "viewer_3d.html")
    generate_3d_viewer(obj_path, results, html_path)

    print(f"\nDone! Mở file này trong browser:")
    print(f"  xdg-open {html_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export lung mesh + 3D viewer")
    parser.add_argument("--mhd",       required=False, default=None,  help="Path to .mhd file")
    parser.add_argument("--det_ckpt",  default=f"{cfg.CKPT_DIR}/retinanet_best.pth")
    parser.add_argument("--cls_ckpt",  default=f"{cfg.CKPT_DIR}/cls_best.pth")
    parser.add_argument("--out_dir",   default="output/vis/3d")
    parser.add_argument("--step_size", type=int, default=4,
                        help="Marching cubes step (4=fast, 2=smoother)")
    parser.add_argument("--dicom_dir", default=None,
                        help="Thay thế --mhd: thư mục DICOM")
    args = parser.parse_args()

    # Convert DICOM nếu cần
    if args.dicom_dir and not args.mhd:
        import tempfile, shutil
        from preprocess import dicom_to_mhd
        tmp = tempfile.mkdtemp()
        args.mhd = os.path.join(tmp, "scan.mhd")
        dicom_to_mhd(args.dicom_dir, args.mhd)

    main(args)