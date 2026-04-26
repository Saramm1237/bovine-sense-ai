"""
Gemelo Digital 3D de la vaca usando Three.js embebido en Streamlit.
La vaca cambia de animación/color según el estado predicho por el modelo.
"""

import streamlit.components.v1 as components


def render_digital_twin(estado: str, cow_id: str, metricas: dict, height: int = 520):
    """
    Renderiza un modelo 3D interactivo de una vaca cuyo comportamiento
    refleja el estado fisiológico predicho.

    estado: 'NORMAL' | 'CELO' | 'ENFERMA'
    metricas: dict con pasos_min, temp_corporal, freq_cardiaca, etc.
    """

    # Mapeo de estados a comportamiento visual
    estado_config = {
        "NORMAL": {
            "color": 0x8B6F47,      # marrón sano
            "spot_color": 0x2C2416,
            "vel_animacion": 1.0,
            "intensidad_respiracion": 0.05,
            "label": "✓ NORMAL",
            "label_color": "#16a34a",
        },
        "CELO": {
            "color": 0xC97B5C,      # rojizo (más activa)
            "spot_color": 0x2C2416,
            "vel_animacion": 2.5,
            "intensidad_respiracion": 0.12,
            "label": "♥ EN CELO",
            "label_color": "#e11d48",
        },
        "ENFERMA": {
            "color": 0x7A6B5A,      # apagado
            "spot_color": 0x1F1812,
            "vel_animacion": 0.4,
            "intensidad_respiracion": 0.18,  # respiración agitada
            "label": "⚠ ENFERMA",
            "label_color": "#ea580c",
        },
    }

    cfg = estado_config.get(estado, estado_config["NORMAL"])

    pasos = metricas.get("pasos_min", 22)
    temp = metricas.get("temp_corporal", 38.6)
    fc = metricas.get("freq_cardiaca", 65)

    html = f"""
<!DOCTYPE html>
<html>
<head>
<style>
  body {{ margin: 0; padding: 0; background: linear-gradient(180deg,#e0f2fe 0%,#f0fdf4 100%); font-family: -apple-system, system-ui, sans-serif; overflow: hidden; }}
  #container {{ position: relative; width: 100%; height: {height}px; }}
  #canvas-host {{ width: 100%; height: 100%; }}
  .info-panel {{ position: absolute; top: 12px; left: 12px; background: rgba(255,255,255,0.92); padding: 10px 14px; border-radius: 10px; backdrop-filter: blur(8px); box-shadow: 0 4px 14px rgba(0,0,0,0.08); font-size: 12px; }}
  .info-panel .id {{ font-weight: 700; color: #0f172a; font-size: 13px; }}
  .info-panel .status {{ font-weight: 700; color: {cfg['label_color']}; margin-top: 4px; font-size: 13px; }}
  .metrics {{ position: absolute; top: 12px; right: 12px; background: rgba(255,255,255,0.92); padding: 10px 14px; border-radius: 10px; backdrop-filter: blur(8px); box-shadow: 0 4px 14px rgba(0,0,0,0.08); font-size: 11px; min-width: 140px; }}
  .metric-row {{ display: flex; justify-content: space-between; gap: 10px; margin: 3px 0; color: #475569; }}
  .metric-row b {{ color: #0f172a; }}
  .heart {{ color: #e11d48; animation: beat {60/max(fc,30)}s infinite; display: inline-block; }}
  @keyframes beat {{ 0%, 100% {{ transform: scale(1); }} 50% {{ transform: scale(1.3); }} }}
  .controls {{ position: absolute; bottom: 12px; left: 50%; transform: translateX(-50%); background: rgba(255,255,255,0.92); padding: 6px 14px; border-radius: 20px; font-size: 11px; color: #64748b; backdrop-filter: blur(8px); }}
</style>
</head>
<body>
<div id="container">
  <div id="canvas-host"></div>
  <div class="info-panel">
    <div class="id">🐄 {cow_id}</div>
    <div class="status">{cfg['label']}</div>
  </div>
  <div class="metrics">
    <div class="metric-row"><span>Pasos/min</span><b>{pasos:.1f}</b></div>
    <div class="metric-row"><span>Temp.</span><b>{temp:.2f}°C</b></div>
    <div class="metric-row"><span><span class="heart">♥</span> FC</span><b>{fc:.0f} lpm</b></div>
  </div>
  <div class="controls">🖱️ Arrastra para rotar · Rueda para zoom</div>
</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
(function(){{
  const host = document.getElementById('canvas-host');
  const W = host.clientWidth, H = host.clientHeight;

  const scene = new THREE.Scene();
  scene.fog = new THREE.Fog(0xe0f2fe, 8, 20);

  const camera = new THREE.PerspectiveCamera(45, W/H, 0.1, 100);
  camera.position.set(4, 2.5, 5);
  camera.lookAt(0, 0.8, 0);

  const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
  renderer.setSize(W, H);
  renderer.setPixelRatio(window.devicePixelRatio);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  host.appendChild(renderer.domElement);

  // Iluminación
  const amb = new THREE.AmbientLight(0xffffff, 0.55);
  scene.add(amb);
  const sun = new THREE.DirectionalLight(0xffffff, 0.9);
  sun.position.set(5, 8, 4);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  scene.add(sun);
  const rim = new THREE.DirectionalLight(0xb3e5fc, 0.4);
  rim.position.set(-5, 3, -5);
  scene.add(rim);

  // Suelo (pasto)
  const groundGeo = new THREE.CircleGeometry(8, 48);
  const groundMat = new THREE.MeshStandardMaterial({{ color: 0x86c47a, roughness: 0.9 }});
  const ground = new THREE.Mesh(groundGeo, groundMat);
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  scene.add(ground);

  // Construcción de la vaca
  const cow = new THREE.Group();
  const bodyMat = new THREE.MeshStandardMaterial({{ color: 0x{cfg['color']:06x}, roughness: 0.7 }});
  const spotMat = new THREE.MeshStandardMaterial({{ color: 0x{cfg['spot_color']:06x}, roughness: 0.8 }});
  const pinkMat = new THREE.MeshStandardMaterial({{ color: 0xf5b8c1, roughness: 0.6 }});
  const hornMat = new THREE.MeshStandardMaterial({{ color: 0xf5e9d4, roughness: 0.4 }});
  const hoofMat = new THREE.MeshStandardMaterial({{ color: 0x2a1f15, roughness: 0.5 }});

  // Cuerpo (torso) — elipsoide
  const torso = new THREE.Mesh(new THREE.SphereGeometry(0.85, 24, 18), bodyMat);
  torso.scale.set(1.6, 0.95, 1.0);
  torso.position.y = 1.35;
  torso.castShadow = true;
  cow.add(torso);

  // Manchas en el torso
  for (let i = 0; i < 5; i++) {{
    const spot = new THREE.Mesh(new THREE.SphereGeometry(0.18 + Math.random()*0.12, 12, 10), spotMat);
    const a = (i/5) * Math.PI * 2;
    spot.position.set(Math.cos(a)*1.0, 1.35 + (Math.random()-0.5)*0.4, Math.sin(a)*0.85);
    spot.scale.set(1.4, 0.3, 1.2);
    cow.add(spot);
  }}

  // Cuello + cabeza
  const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.42, 0.5, 12), bodyMat);
  neck.position.set(1.15, 1.55, 0);
  neck.rotation.z = -0.4;
  neck.castShadow = true;
  cow.add(neck);

  const head = new THREE.Mesh(new THREE.SphereGeometry(0.42, 18, 14), bodyMat);
  head.scale.set(1.2, 0.95, 0.9);
  head.position.set(1.55, 1.78, 0);
  head.castShadow = true;
  cow.add(head);

  // Hocico
  const muzzle = new THREE.Mesh(new THREE.SphereGeometry(0.22, 14, 12), pinkMat);
  muzzle.scale.set(1.3, 0.85, 0.85);
  muzzle.position.set(1.95, 1.7, 0);
  cow.add(muzzle);

  // Ojos
  const eyeGeo = new THREE.SphereGeometry(0.06, 10, 8);
  const eyeMat = new THREE.MeshStandardMaterial({{ color: 0x000000 }});
  [-1, 1].forEach(s => {{
    const eye = new THREE.Mesh(eyeGeo, eyeMat);
    eye.position.set(1.7, 1.92, 0.27 * s);
    cow.add(eye);
  }});

  // Orejas
  [-1, 1].forEach(s => {{
    const ear = new THREE.Mesh(new THREE.SphereGeometry(0.15, 10, 8), bodyMat);
    ear.scale.set(0.4, 1, 1.4);
    ear.position.set(1.45, 2.1, 0.35 * s);
    ear.rotation.z = 0.3;
    cow.add(ear);
  }});

  // Cuernos
  [-1, 1].forEach(s => {{
    const horn = new THREE.Mesh(new THREE.ConeGeometry(0.08, 0.3, 10), hornMat);
    horn.position.set(1.45, 2.25, 0.18 * s);
    horn.rotation.z = -0.3;
    horn.rotation.x = -0.2 * s;
    cow.add(horn);
  }});

  // Patas (cilindros + pezuñas)
  const legPositions = [
    [ 0.8, 0.7,  0.45], [ 0.8, 0.7, -0.45],
    [-0.8, 0.7,  0.45], [-0.8, 0.7, -0.45],
  ];
  const legs = [];
  legPositions.forEach((p, i) => {{
    const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.13, 0.11, 1.0, 10), bodyMat);
    leg.position.set(p[0], p[1], p[2]);
    leg.castShadow = true;
    cow.add(leg);
    legs.push(leg);
    const hoof = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.14, 0.12, 10), hoofMat);
    hoof.position.set(p[0], 0.15, p[2]);
    cow.add(hoof);
  }});

  // Cola
  const tail = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.03, 0.7, 8), bodyMat);
  tail.position.set(-1.35, 1.45, 0);
  tail.rotation.z = 0.6;
  cow.add(tail);
  const tailTip = new THREE.Mesh(new THREE.SphereGeometry(0.1, 10, 8), spotMat);
  tailTip.position.set(-1.7, 1.1, 0);
  cow.add(tailTip);

  // Ubre (visible desde abajo)
  const udder = new THREE.Mesh(new THREE.SphereGeometry(0.3, 14, 10), pinkMat);
  udder.scale.set(1.0, 0.7, 1.2);
  udder.position.set(-0.1, 0.85, 0);
  cow.add(udder);

  scene.add(cow);

  // Indicador de "alerta" (anillo flotante para CELO/ENFERMA)
  const alertColor = '{cfg["label_color"]}';
  let alertRing = null;
  if ('{estado}' !== 'NORMAL') {{
    const ringColor = '{estado}' === 'CELO' ? 0xe11d48 : 0xea580c;
    const ringGeo = new THREE.TorusGeometry(1.8, 0.04, 8, 48);
    const ringMat = new THREE.MeshBasicMaterial({{ color: ringColor, transparent: true, opacity: 0.7 }});
    alertRing = new THREE.Mesh(ringGeo, ringMat);
    alertRing.position.y = 2.7;
    alertRing.rotation.x = Math.PI / 2;
    scene.add(alertRing);
  }}

  // Controles de cámara (rotación con drag)
  let isDragging = false, prevX = 0, prevY = 0;
  let camAngle = 0, camHeight = 2.5, camDist = 6.5;
  const dom = renderer.domElement;
  dom.addEventListener('mousedown', e => {{ isDragging = true; prevX = e.clientX; prevY = e.clientY; }});
  dom.addEventListener('mouseup',   () => isDragging = false);
  dom.addEventListener('mouseleave',() => isDragging = false);
  dom.addEventListener('mousemove', e => {{
    if (!isDragging) return;
    camAngle -= (e.clientX - prevX) * 0.01;
    camHeight = Math.max(0.5, Math.min(5, camHeight - (e.clientY - prevY) * 0.02));
    prevX = e.clientX; prevY = e.clientY;
  }});
  dom.addEventListener('wheel', e => {{
    e.preventDefault();
    camDist = Math.max(3, Math.min(12, camDist + e.deltaY * 0.005));
  }}, {{ passive: false }});

  // Touch (mobile)
  dom.addEventListener('touchstart', e => {{ if(e.touches.length===1){{ isDragging=true; prevX=e.touches[0].clientX; prevY=e.touches[0].clientY; }}}});
  dom.addEventListener('touchend',   () => isDragging = false);
  dom.addEventListener('touchmove',  e => {{
    if (!isDragging || e.touches.length!==1) return;
    camAngle -= (e.touches[0].clientX - prevX) * 0.01;
    camHeight = Math.max(0.5, Math.min(5, camHeight - (e.touches[0].clientY - prevY) * 0.02));
    prevX = e.touches[0].clientX; prevY = e.touches[0].clientY;
  }});

  // Animación
  const VEL = {cfg['vel_animacion']};
  const INT_RESP = {cfg['intensidad_respiracion']};
  let t = 0;

  function animate() {{
    requestAnimationFrame(animate);
    t += 0.016;

    // Cámara orbital
    camera.position.x = Math.cos(camAngle) * camDist;
    camera.position.z = Math.sin(camAngle) * camDist;
    camera.position.y = camHeight;
    camera.lookAt(0, 1.3, 0);

    // Respiración (escala del torso)
    const breath = 1 + Math.sin(t * 2.5 * VEL) * INT_RESP;
    torso.scale.y = 0.95 * breath;

    // Movimiento de patas (caminata si activa)
    legs.forEach((leg, i) => {{
      const phase = (i % 2 === 0) ? 0 : Math.PI;
      leg.position.y = 0.7 + Math.abs(Math.sin(t * 2 * VEL + phase)) * 0.05 * VEL;
    }});

    // Movimiento de cola
    tail.rotation.y = Math.sin(t * 1.5 * VEL) * 0.3;
    tailTip.position.x = -1.7 + Math.sin(t * 1.5 * VEL) * 0.15;

    // Cabeza balanceándose
    head.rotation.y = Math.sin(t * 0.8 * VEL) * 0.15;

    // Anillo de alerta pulsante
    if (alertRing) {{
      alertRing.rotation.z += 0.02;
      const pulse = 1 + Math.sin(t * 3) * 0.15;
      alertRing.scale.set(pulse, pulse, 1);
      alertRing.material.opacity = 0.5 + Math.sin(t * 3) * 0.25;
    }}

    renderer.render(scene, camera);
  }}
  animate();

  // Resize
  window.addEventListener('resize', () => {{
    const w = host.clientWidth, h = host.clientHeight;
    camera.aspect = w/h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
  }});
}})();
</script>
</body>
</html>
"""
    components.html(html, height=height + 10, scrolling=False)
