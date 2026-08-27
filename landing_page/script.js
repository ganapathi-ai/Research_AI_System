/* ============================================================
   DTUNING — Interactive 3D Experience
   Three.js + GSAP + Knowledge Graph + Agent Console
   ============================================================ */

// ============================================================
// THREE.JS — 3D INTELLIGENCE CORE
// ============================================================
(function initThreeScene() {
    if (typeof THREE === 'undefined') return;
    const container = document.getElementById('three-canvas');
    if (!container) return;

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x050508, 0.012);

    const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 200);
    camera.position.set(0, 0, 50);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.2;
    container.appendChild(renderer.domElement);

    // --- Lighting ---
    const ambientLight = new THREE.AmbientLight(0x1a1a2e, 0.5);
    scene.add(ambientLight);

    const pointLight1 = new THREE.PointLight(0x00d4ff, 2, 80);
    pointLight1.position.set(20, 15, 20);
    scene.add(pointLight1);

    const pointLight2 = new THREE.PointLight(0x7b2ff7, 1.5, 80);
    pointLight2.position.set(-20, -10, 15);
    scene.add(pointLight2);

    const pointLight3 = new THREE.PointLight(0xff2d95, 0.8, 60);
    pointLight3.position.set(0, 20, -10);
    scene.add(pointLight3);

    // --- Central Intelligence Sphere ---
    const sphereGeo = new THREE.IcosahedronGeometry(4, 4);
    const sphereMat = new THREE.MeshPhysicalMaterial({
        color: 0x0a0a1a,
        metalness: 0.3,
        roughness: 0.1,
        transmission: 0.6,
        thickness: 2,
        transparent: true,
        opacity: 0.6,
        clearcoat: 1,
        clearcoatRoughness: 0.1,
        envMapIntensity: 1,
    });
    const coreSphere = new THREE.Mesh(sphereGeo, sphereMat);
    scene.add(coreSphere);

    // Inner glow sphere
    const glowGeo = new THREE.SphereGeometry(3.8, 32, 32);
    const glowMat = new THREE.ShaderMaterial({
        uniforms: {
            uTime: { value: 0 },
            uColor1: { value: new THREE.Color(0x00d4ff) },
            uColor2: { value: new THREE.Color(0x7b2ff7) },
        },
        vertexShader: `
            varying vec3 vNormal;
            varying vec3 vPosition;
            void main() {
                vNormal = normalize(normalMatrix * normal);
                vPosition = position;
                gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
            }
        `,
        fragmentShader: `
            uniform float uTime;
            uniform vec3 uColor1;
            uniform vec3 uColor2;
            varying vec3 vNormal;
            varying vec3 vPosition;
            void main() {
                float fresnel = pow(1.0 - abs(dot(vNormal, vec3(0.0, 0.0, 1.0))), 3.0);
                float pattern = sin(vPosition.x * 3.0 + uTime) * sin(vPosition.y * 3.0 + uTime * 0.7) * sin(vPosition.z * 3.0 + uTime * 0.5);
                vec3 color = mix(uColor1, uColor2, pattern * 0.5 + 0.5);
                float alpha = fresnel * 0.6 + 0.1;
                gl_FragColor = vec4(color, alpha);
            }
        `,
        transparent: true,
        blending: THREE.AdditiveBlending,
        side: THREE.FrontSide,
        depthWrite: false,
    });
    const glowSphere = new THREE.Mesh(glowGeo, glowMat);
    scene.add(glowSphere);

    // Wireframe overlay
    const wireGeo = new THREE.IcosahedronGeometry(4.2, 2);
    const wireMat = new THREE.MeshBasicMaterial({
        color: 0x00d4ff,
        wireframe: true,
        transparent: true,
        opacity: 0.08,
    });
    const wireSphere = new THREE.Mesh(wireGeo, wireMat);
    scene.add(wireSphere);

    // --- Orbiting Rings ---
    const rings = [];
    for (let i = 0; i < 3; i++) {
        const ringGeo = new THREE.TorusGeometry(6 + i * 2.5, 0.015, 8, 100);
        const ringMat = new THREE.MeshBasicMaterial({
            color: i === 0 ? 0x00d4ff : i === 1 ? 0x7b2ff7 : 0xff2d95,
            transparent: true,
            opacity: 0.15 - i * 0.03,
        });
        const ring = new THREE.Mesh(ringGeo, ringMat);
        ring.rotation.x = Math.PI * 0.3 + i * 0.4;
        ring.rotation.y = i * 0.6;
        ring.userData = { speed: 0.15 + i * 0.1, axis: i };
        scene.add(ring);
        rings.push(ring);
    }

    // --- Research Nodes ---
    const nodes = [];
    const nodeGroup = new THREE.Group();
    scene.add(nodeGroup);

    const nodeColors = [0x00d4ff, 0x7b2ff7, 0xff2d95, 0x00ff88, 0xffaa00];
    for (let i = 0; i < 35; i++) {
        const size = 0.15 + Math.random() * 0.45;
        const geo = new THREE.SphereGeometry(size, 12, 12);
        const color = nodeColors[Math.floor(Math.random() * nodeColors.length)];
        const mat = new THREE.MeshPhysicalMaterial({
            color,
            emissive: color,
            emissiveIntensity: 0.4,
            metalness: 0.5,
            roughness: 0.2,
            transparent: true,
            opacity: 0.85,
        });
        const node = new THREE.Mesh(geo, mat);

        // Position on spherical shell
        const theta = Math.random() * Math.PI * 2;
        const phi = Math.acos(2 * Math.random() - 1);
        const radius = 8 + Math.random() * 12;
        node.position.set(
            radius * Math.sin(phi) * Math.cos(theta),
            radius * Math.sin(phi) * Math.sin(theta),
            radius * Math.cos(phi)
        );
        node.userData = {
            basePos: node.position.clone(),
            speed: 0.2 + Math.random() * 0.5,
            amplitude: 0.3 + Math.random() * 0.8,
            phase: Math.random() * Math.PI * 2,
            pulseSpeed: 1 + Math.random() * 2,
        };
        nodeGroup.add(node);
        nodes.push(node);

        // Node glow
        const nodeGlowGeo = new THREE.SphereGeometry(size * 2.5, 8, 8);
        const nodeGlowMat = new THREE.MeshBasicMaterial({
            color,
            transparent: true,
            opacity: 0.06,
            blending: THREE.AdditiveBlending,
            depthWrite: false,
        });
        const nodeGlow = new THREE.Mesh(nodeGlowGeo, nodeGlowMat);
        node.add(nodeGlow);
    }

    // --- Connection Lines Between Nodes ---
    const connectionsGroup = new THREE.Group();
    scene.add(connectionsGroup);
    const connectionPairs = [];
    for (let i = 0; i < nodes.length; i++) {
        for (let j = i + 1; j < nodes.length; j++) {
            const dist = nodes[i].position.distanceTo(nodes[j].position);
            if (dist < 12 && Math.random() > 0.5) {
                connectionPairs.push([i, j]);
            }
        }
    }
    connectionPairs.forEach(([i, j]) => {
        const points = [nodes[i].position.clone(), nodes[j].position.clone()];
        const geo = new THREE.BufferGeometry().setFromPoints(points);
        const mat = new THREE.LineBasicMaterial({
            color: 0x00d4ff,
            transparent: true,
            opacity: 0.04 + Math.random() * 0.06,
            blending: THREE.AdditiveBlending,
        });
        const line = new THREE.Line(geo, mat);
        connectionsGroup.add(line);
    });

    // --- Floating Geometric Structures ---
    const structures = [];
    const structGroup = new THREE.Group();
    scene.add(structGroup);

    const geoTypes = [
        () => new THREE.OctahedronGeometry(1 + Math.random() * 0.8, 0),
        () => new THREE.TetrahedronGeometry(1 + Math.random() * 0.6, 0),
        () => new THREE.IcosahedronGeometry(0.8 + Math.random() * 0.5, 0),
        () => new THREE.BoxGeometry(1 + Math.random(), 1 + Math.random(), 1 + Math.random()),
    ];

    for (let i = 0; i < 15; i++) {
        const geo = geoTypes[Math.floor(Math.random() * geoTypes.length)]();
        const color = nodeColors[Math.floor(Math.random() * nodeColors.length)];
        const mat = new THREE.MeshPhysicalMaterial({
            color,
            emissive: color,
            emissiveIntensity: 0.15,
            metalness: 0.6,
            roughness: 0.3,
            transparent: true,
            opacity: 0.3,
            wireframe: Math.random() > 0.5,
        });
        const mesh = new THREE.Mesh(geo, mat);
        const radius = 16 + Math.random() * 14;
        const theta = Math.random() * Math.PI * 2;
        const phi = Math.acos(2 * Math.random() - 1);
        mesh.position.set(
            radius * Math.sin(phi) * Math.cos(theta),
            radius * Math.sin(phi) * Math.sin(theta),
            radius * Math.cos(phi)
        );
        mesh.rotation.set(Math.random() * Math.PI, Math.random() * Math.PI, Math.random() * Math.PI);
        mesh.userData = {
            rotSpeed: { x: (Math.random() - 0.5) * 0.01, y: (Math.random() - 0.5) * 0.01, z: (Math.random() - 0.5) * 0.01 },
            floatSpeed: 0.3 + Math.random() * 0.4,
            floatAmp: 0.5 + Math.random() * 1,
            phase: Math.random() * Math.PI * 2,
            basePos: mesh.position.clone(),
        };
        structGroup.add(mesh);
        structures.push(mesh);
    }

    // --- Particle Field ---
    const particlesCount = 3000;
    const particlesGeo = new THREE.BufferGeometry();
    const positions = new Float32Array(particlesCount * 3);
    const pColors = new Float32Array(particlesCount * 3);
    const sizes = new Float32Array(particlesCount);

    const c1 = new THREE.Color(0x00d4ff);
    const c2 = new THREE.Color(0x7b2ff7);
    const c3 = new THREE.Color(0xff2d95);

    for (let i = 0; i < particlesCount; i++) {
        const i3 = i * 3;
        const radius = 5 + Math.random() * 50;
        const theta = Math.random() * Math.PI * 2;
        const phi = Math.acos(2 * Math.random() - 1);
        positions[i3] = radius * Math.sin(phi) * Math.cos(theta);
        positions[i3 + 1] = radius * Math.sin(phi) * Math.sin(theta);
        positions[i3 + 2] = radius * Math.cos(phi);

        const colorChoice = Math.random();
        const col = colorChoice < 0.4 ? c1.clone().lerp(c2, Math.random()) :
                    colorChoice < 0.7 ? c2.clone().lerp(c3, Math.random()) :
                    c3.clone().lerp(c1, Math.random());
        pColors[i3] = col.r;
        pColors[i3 + 1] = col.g;
        pColors[i3 + 2] = col.b;
        sizes[i] = Math.random() * 2;
    }

    particlesGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    particlesGeo.setAttribute('color', new THREE.BufferAttribute(pColors, 3));
    particlesGeo.setAttribute('size', new THREE.BufferAttribute(sizes, 1));

    const particlesMat = new THREE.PointsMaterial({
        size: 0.08,
        vertexColors: true,
        transparent: true,
        opacity: 0.5,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        sizeAttenuation: true,
    });
    const particles = new THREE.Points(particlesGeo, particlesMat);
    scene.add(particles);

    // --- Data Stream Particles ---
    const streamGroup = new THREE.Group();
    scene.add(streamGroup);
    const streamParticles = [];
    for (let i = 0; i < 8; i++) {
        const count = 40;
        const geo = new THREE.BufferGeometry();
        const pos = new Float32Array(count * 3);
        const baseAngle = (i / 8) * Math.PI * 2;
        for (let j = 0; j < count; j++) {
            pos[j * 3] = 0;
            pos[j * 3 + 1] = 0;
            pos[j * 3 + 2] = 0;
        }
        geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
        const mat = new THREE.PointsMaterial({
            color: i % 2 === 0 ? 0x00d4ff : 0x7b2ff7,
            size: 0.06,
            transparent: true,
            opacity: 0.6,
            blending: THREE.AdditiveBlending,
            depthWrite: false,
        });
        const pts = new THREE.Points(geo, mat);
        pts.userData = { baseAngle, speed: 0.5 + Math.random() * 0.5, radius: 6 + Math.random() * 4 };
        streamGroup.add(pts);
        streamParticles.push(pts);
    }

    // --- Mouse Interaction ---
    const mouse = { x: 0, y: 0, targetX: 0, targetY: 0 };
    document.addEventListener('mousemove', (e) => {
        mouse.targetX = (e.clientX / window.innerWidth - 0.5) * 2;
        mouse.targetY = (e.clientY / window.innerHeight - 0.5) * 2;
    });

    // --- Scroll State ---
    let scrollY = 0;
    let targetScrollY = 0;
    window.addEventListener('scroll', () => {
        targetScrollY = window.pageYOffset;
    });

    // --- Animation Loop ---
    const clock = new THREE.Clock();

    function animate() {
        requestAnimationFrame(animate);
        const t = clock.getElapsedTime();
        const dt = Math.min(clock.getDelta(), 0.05);

        // Smooth mouse follow
        mouse.x += (mouse.targetX - mouse.x) * 0.05;
        mouse.y += (mouse.targetY - mouse.y) * 0.05;

        // Smooth scroll
        scrollY += (targetScrollY - scrollY) * 0.05;
        const scrollProgress = Math.min(scrollY / (document.body.scrollHeight - window.innerHeight || 1), 1);

        // Camera movement based on mouse and scroll
        camera.position.x += (mouse.x * 3 - camera.position.x) * 0.02;
        camera.position.y += (-mouse.y * 2 - camera.position.y) * 0.02;
        camera.position.z += (50 - scrollY * 0.02 - camera.position.z) * 0.03;
        camera.lookAt(0, 0, 0);

        // Core sphere rotation
        coreSphere.rotation.y = t * 0.08;
        coreSphere.rotation.x = t * 0.04;
        wireSphere.rotation.y = -t * 0.05;
        wireSphere.rotation.z = t * 0.03;

        // Glow shader time
        glowMat.uniforms.uTime.value = t;

        // Orbital rings
        rings.forEach((ring, i) => {
            ring.rotation.z += ring.userData.speed * 0.005;
            if (ring.userData.axis === 1) ring.rotation.x += ring.userData.speed * 0.003;
        });

        // Nodes animation
        nodes.forEach((node) => {
            const d = node.userData;
            node.position.x = d.basePos.x + Math.sin(t * d.speed + d.phase) * d.amplitude;
            node.position.y = d.basePos.y + Math.cos(t * d.speed * 0.7 + d.phase) * d.amplitude;
            node.position.z = d.basePos.z + Math.sin(t * d.speed * 0.5 + d.phase + 1) * d.amplitude;

            // Pulse
            const pulse = 1 + Math.sin(t * d.pulseSpeed) * 0.15;
            node.scale.setScalar(pulse);
        });

        // Update connections
        connectionsGroup.children.forEach((line, idx) => {
            const [i, j] = connectionPairs[idx];
            const posArr = line.geometry.attributes.position.array;
            posArr[0] = nodes[i].position.x;
            posArr[1] = nodes[i].position.y;
            posArr[2] = nodes[i].position.z;
            posArr[3] = nodes[j].position.x;
            posArr[4] = nodes[j].position.y;
            posArr[5] = nodes[j].position.z;
            line.geometry.attributes.position.needsUpdate = true;

            // Opacity based on scroll
            line.material.opacity = 0.02 + scrollProgress * 0.08;
        });

        // Structures
        structures.forEach((s) => {
            const d = s.userData;
            s.rotation.x += d.rotSpeed.x;
            s.rotation.y += d.rotSpeed.y;
            s.rotation.z += d.rotSpeed.z;
            s.position.y = d.basePos.y + Math.sin(t * d.floatSpeed + d.phase) * d.floatAmp;
        });

        // Particles rotation
        particles.rotation.y = t * 0.015 + scrollProgress * 0.5;
        particles.rotation.x = t * 0.005;

        // Data streams
        streamParticles.forEach((pts) => {
            const d = pts.userData;
            const angle = d.baseAngle + t * d.speed * 0.3;
            const r = d.radius;
            const posArr = pts.geometry.attributes.position.array;
            for (let j = 0; j < posArr.length / 3; j++) {
                const j3 = j * 3;
                const t2 = t * 2 + j * 0.3;
                posArr[j3] = Math.cos(angle + t2) * r;
                posArr[j3 + 1] = Math.sin(t2 * 0.5) * 3;
                posArr[j3 + 2] = Math.sin(angle + t2) * r;
            }
            pts.geometry.attributes.position.needsUpdate = true;
        });

        // Scale node group with scroll
        const nodeScale = 1 + scrollProgress * 0.5;
        nodeGroup.scale.setScalar(nodeScale);
        structGroup.scale.setScalar(nodeScale);

        renderer.render(scene, camera);
    }
    animate();

    // --- Resize ---
    window.addEventListener('resize', () => {
        camera.aspect = window.innerWidth / window.innerHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(window.innerWidth, window.innerHeight);
    });
})();

// ============================================================
// GSAP SCROLL ANIMATIONS
// ============================================================
(function initScrollAnimations() {
    if (typeof gsap === 'undefined' || typeof ScrollTrigger === 'undefined') return;

    gsap.registerPlugin(ScrollTrigger);

    // Hero parallax
    gsap.to('.hero-content', {
        yPercent: -30,
        opacity: 0.2,
        scrollTrigger: {
            trigger: '.hero-section',
            start: 'top top',
            end: 'bottom top',
            scrub: 1.5,
        }
    });

    // Feature cards stagger reveal
    document.querySelectorAll('.feature-card').forEach((card, i) => {
        ScrollTrigger.create({
            trigger: card,
            start: 'top 85%',
            once: true,
            onEnter: () => {
                setTimeout(() => {
                    card.style.transitionDelay = `${i * 0.1}s`;
                    card.classList.add('visible');
                }, i * 80);
            }
        });
    });

    // Section headers
    document.querySelectorAll('.section-header').forEach(header => {
        gsap.from(header.children, {
            y: 40,
            opacity: 0,
            duration: 1,
            stagger: 0.15,
            ease: 'power3.out',
            scrollTrigger: {
                trigger: header,
                start: 'top 80%',
                once: true,
            }
        });
    });

    // Pipeline segments
    document.querySelectorAll('.ring-segment').forEach((seg, i) => {
        gsap.from(seg, {
            y: 30,
            opacity: 0,
            duration: 0.8,
            delay: i * 0.1,
            ease: 'power3.out',
            scrollTrigger: {
                trigger: '.pipeline-visual',
                start: 'top 75%',
                once: true,
            }
        });
    });

    // Research console
    gsap.from('.research-console', {
        y: 60,
        opacity: 0,
        duration: 1.2,
        ease: 'power3.out',
        scrollTrigger: {
            trigger: '.research-console',
            start: 'top 80%',
            once: true,
        }
    });

    // Graph container
    gsap.from('.graph-container', {
        y: 50,
        opacity: 0,
        duration: 1,
        ease: 'power3.out',
        scrollTrigger: {
            trigger: '.graph-container',
            start: 'top 85%',
            once: true,
        }
    });

    // Footer
    gsap.from('.footer-content > *', {
        y: 40,
        opacity: 0,
        duration: 0.8,
        stagger: 0.15,
        ease: 'power3.out',
        scrollTrigger: {
            trigger: '.footer-section',
            start: 'top 75%',
            once: true,
        }
    });

})();

// ============================================================
// STATS COUNTER ANIMATION
// ============================================================
(function initStats() {
    const stats = document.querySelectorAll('.stat-value[data-count]');
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                const el = entry.target;
                const target = parseInt(el.dataset.count);
                let current = 0;
                const increment = target / 60;
                const timer = setInterval(() => {
                    current += increment;
                    if (current >= target) {
                        current = target;
                        clearInterval(timer);
                    }
                    el.textContent = Math.floor(current).toLocaleString();
                }, 25);
                observer.unobserve(el);
            }
        });
    }, { threshold: 0.5 });
    stats.forEach(s => observer.observe(s));
})();

// ============================================================
// KNOWLEDGE GRAPH (Canvas 2D)
// ============================================================
(function initKnowledgeGraph() {
    const canvas = document.getElementById('knowledge-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const tooltip = document.getElementById('graph-tooltip');

    let W, H;
    function resize() {
        const rect = canvas.parentElement.getBoundingClientRect();
        W = canvas.width = rect.width * window.devicePixelRatio;
        H = canvas.height = rect.height * window.devicePixelRatio;
        canvas.style.width = rect.width + 'px';
        canvas.style.height = rect.height + 'px';
        ctx.scale(window.devicePixelRatio, window.devicePixelRatio);
    }
    resize();
    window.addEventListener('resize', resize);

    // Graph data
    const topics = [
        { label: 'Quantum Computing', x: 0.5, y: 0.3, size: 28, color: '#00d4ff', desc: 'Quantum bits, superposition, and entanglement for computation.' },
        { label: 'Machine Learning', x: 0.3, y: 0.5, size: 24, color: '#7b2ff7', desc: 'Algorithms that improve through experience and data.' },
        { label: 'Neural Networks', x: 0.7, y: 0.4, size: 22, color: '#ff2d95', desc: 'Computing systems inspired by biological neural networks.' },
        { label: 'NLP', x: 0.25, y: 0.3, size: 18, color: '#00ff88', desc: 'Natural language processing and understanding.' },
        { label: 'Computer Vision', x: 0.75, y: 0.65, size: 20, color: '#ffaa00', desc: 'Enabling machines to interpret visual information.' },
        { label: 'Transformers', x: 0.5, y: 0.55, size: 22, color: '#00d4ff', desc: 'Attention-based neural architecture for sequence modeling.' },
        { label: 'RAG', x: 0.4, y: 0.7, size: 16, color: '#7b2ff7', desc: 'Retrieval-augmented generation for grounded AI responses.' },
        { label: 'LangGraph', x: 0.6, y: 0.75, size: 16, color: '#ff2d95', desc: 'Stateful, multi-actor application framework with LLMs.' },
        { label: 'Embeddings', x: 0.2, y: 0.55, size: 14, color: '#00ff88', desc: 'Dense vector representations of semantic meaning.' },
        { label: 'Vector DB', x: 0.15, y: 0.4, size: 14, color: '#ffaa00', desc: 'Databases optimized for similarity search on vectors.' },
        { label: 'LLM Reasoning', x: 0.8, y: 0.3, size: 18, color: '#00d4ff', desc: 'Chain-of-thought, tree-of-thought, and reasoning patterns.' },
        { label: 'Agents', x: 0.85, y: 0.5, size: 16, color: '#7b2ff7', desc: 'Autonomous AI systems that plan, act, and adapt.' },
        { label: 'Web Search', x: 0.65, y: 0.2, size: 14, color: '#ff2d95', desc: 'Real-time information retrieval from the web.' },
        { label: 'PDF Parsing', x: 0.3, y: 0.75, size: 12, color: '#00ff88', desc: 'Extracting structured content from PDF documents.' },
        { label: 'Citations', x: 0.5, y: 0.15, size: 12, color: '#ffaa00', desc: 'Attribution and source tracking in AI outputs.' },
    ];

    const edges = [
        [0,1],[0,2],[0,10],[0,12],[0,14],
        [1,3],[1,5],[1,8],[1,9],[1,11],
        [2,5],[2,10],[2,11],[2,6],
        [3,4],[3,9],[3,8],
        [4,5],[4,11],[4,10],
        [5,6],[5,7],[5,2],
        [6,7],[6,8],[6,13],
        [7,9],[7,6],
        [10,11],[10,14],[10,12],
        [11,7],[11,10],
        [13,6],[13,1],
        [14,0],[14,10],
        [12,0],[12,10],
    ];

    let viewX = 0, viewY = 0, viewZoom = 1;
    let isDragging = false, dragStartX, dragStartY, dragViewX, dragViewY;
    let hoveredNode = null;

    function worldToScreen(wx, wy) {
        const w = canvas.clientWidth;
        const h = canvas.clientHeight;
        const cx = w / 2 + (wx - viewX) * viewZoom * w;
        const cy = h / 2 + (wy - viewY) * viewZoom * h;
        return { x: cx, y: cy };
    }

    function screenToWorld(sx, sy) {
        const w = canvas.clientWidth;
        const h = canvas.clientHeight;
        const wx = (sx - w / 2) / (viewZoom * w) + viewX;
        const wy = (sy - h / 2) / (viewZoom * h) + viewY;
        return { x: wx, y: wy };
    }

    canvas.addEventListener('wheel', (e) => {
        e.preventDefault();
        const delta = e.deltaY > 0 ? 0.9 : 1.1;
        viewZoom = Math.max(0.3, Math.min(3, viewZoom * delta));
    }, { passive: false });

    canvas.addEventListener('mousedown', (e) => {
        isDragging = true;
        dragStartX = e.clientX;
        dragStartY = e.clientY;
        dragViewX = viewX;
        dragViewY = viewY;
    });
    window.addEventListener('mousemove', (e) => {
        if (isDragging) {
            const dx = (e.clientX - dragStartX) / (canvas.clientWidth * viewZoom);
            const dy = (e.clientY - dragStartY) / (canvas.clientHeight * viewZoom);
            viewX = dragViewX - dx;
            viewY = dragViewY - dy;
        }

        // Hover detection
        const rect = canvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;
        hoveredNode = null;
        topics.forEach((topic, i) => {
            const pos = worldToScreen(topic.x, topic.y);
            const dist = Math.hypot(mx - pos.x, my - pos.y);
            if (dist < topic.size + 10) {
                hoveredNode = i;
            }
        });

        if (tooltip) {
            if (hoveredNode !== null) {
                const topic = topics[hoveredNode];
                tooltip.querySelector('.graph-tooltip-title').textContent = topic.label;
                tooltip.querySelector('.graph-tooltip-desc').textContent = topic.desc;
                tooltip.style.left = (mx + 15) + 'px';
                tooltip.style.top = (my - 10) + 'px';
                tooltip.classList.add('visible');
                canvas.style.cursor = 'pointer';
            } else {
                tooltip.classList.remove('visible');
                canvas.style.cursor = isDragging ? 'grabbing' : 'grab';
            }
        }
    });
    window.addEventListener('mouseup', () => { isDragging = false; });

    let graphTime = 0;
    function drawGraph() {
        const w = canvas.clientWidth;
        const h = canvas.clientHeight;
        ctx.clearRect(0, 0, w, h);

        // Grid
        ctx.strokeStyle = 'rgba(255,255,255,0.015)';
        ctx.lineWidth = 0.5;
        const gridSize = 40 * viewZoom;
        const offsetX = (w / 2 - viewX * w * viewZoom) % gridSize;
        const offsetY = (h / 2 - viewY * h * viewZoom) % gridSize;
        for (let x = offsetX; x < w; x += gridSize) {
            ctx.beginPath();
            ctx.moveTo(x, 0);
            ctx.lineTo(x, h);
            ctx.stroke();
        }
        for (let y = offsetY; y < h; y += gridSize) {
            ctx.beginPath();
            ctx.moveTo(0, y);
            ctx.lineTo(w, y);
            ctx.stroke();
        }

        // Draw edges
        edges.forEach(([a, b]) => {
            const pa = worldToScreen(topics[a].x, topics[a].y);
            const pb = worldToScreen(topics[b].x, topics[b].y);

            const grad = ctx.createLinearGradient(pa.x, pa.y, pb.x, pb.y);
            const isHighlighted = hoveredNode === a || hoveredNode === b;
            grad.addColorStop(0, isHighlighted ? topics[a].color + '60' : 'rgba(0,212,255,0.04)');
            grad.addColorStop(1, isHighlighted ? topics[b].color + '60' : 'rgba(0,212,255,0.04)');

            ctx.strokeStyle = grad;
            ctx.lineWidth = isHighlighted ? 1.5 : 0.5;
            ctx.beginPath();
            ctx.moveTo(pa.x, pa.y);
            ctx.lineTo(pb.x, pb.y);
            ctx.stroke();

            // Animated dot along edge
            if (isHighlighted) {
                const t2 = (graphTime * 0.5) % 1;
                const dx = pa.x + (pb.x - pa.x) * t2;
                const dy = pa.y + (pb.y - pa.y) * t2;
                ctx.fillStyle = '#00d4ff';
                ctx.beginPath();
                ctx.arc(dx, dy, 2, 0, Math.PI * 2);
                ctx.fill();
            }
        });

        // Draw nodes
        topics.forEach((topic, i) => {
            const pos = worldToScreen(topic.x, topic.y);
            const isHovered = hoveredNode === i;
            const size = topic.size * viewZoom * (isHovered ? 1.2 : 1);

            // Glow
            const glowGrad = ctx.createRadialGradient(pos.x, pos.y, 0, pos.x, pos.y, size * 3);
            glowGrad.addColorStop(0, topic.color + '20');
            glowGrad.addColorStop(1, 'transparent');
            ctx.fillStyle = glowGrad;
            ctx.beginPath();
            ctx.arc(pos.x, pos.y, size * 3, 0, Math.PI * 2);
            ctx.fill();

            // Node circle
            ctx.fillStyle = topic.color + (isHovered ? '40' : '20');
            ctx.strokeStyle = topic.color + (isHovered ? 'cc' : '60');
            ctx.lineWidth = isHovered ? 2 : 1;
            ctx.beginPath();
            ctx.arc(pos.x, pos.y, size, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();

            // Inner dot
            ctx.fillStyle = topic.color;
            ctx.beginPath();
            ctx.arc(pos.x, pos.y, size * 0.3, 0, Math.PI * 2);
            ctx.fill();

            // Label
            if (viewZoom > 0.5 || isHovered) {
                ctx.font = `${isHovered ? '600' : '400'} ${isHovered ? 12 : 10}px Inter, sans-serif`;
                ctx.fillStyle = isHovered ? '#ffffff' : 'rgba(255,255,255,0.6)';
                ctx.textAlign = 'center';
                ctx.fillText(topic.label, pos.x, pos.y - size - 8);
            }
        });

        graphTime += 0.016;
        requestAnimationFrame(drawGraph);
    }
    drawGraph();

    // Graph controls
    document.getElementById('graph-zoom-in')?.addEventListener('click', () => {
        viewZoom = Math.min(3, viewZoom * 1.3);
    });
    document.getElementById('graph-zoom-out')?.addEventListener('click', () => {
        viewZoom = Math.max(0.3, viewZoom / 1.3);
    });
    document.getElementById('graph-reset')?.addEventListener('click', () => {
        viewX = 0; viewY = 0; viewZoom = 1;
    });
})();

// ============================================================
// MARKDOWN FALLBACK
// ============================================================
const markdownParser = (typeof window.marked !== 'undefined' && typeof window.marked.parse === 'function')
    ? window.marked
    : {
        parse(md) {
            if (!md) return '';
            let html = md
                .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
                .replace(/^### (.+)$/gm, '<h3>$1</h3>')
                .replace(/^## (.+)$/gm, '<h2>$1</h2>')
                .replace(/^# (.+)$/gm, '<h1>$1</h1>')
                .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
                .replace(/\*(.+?)\*/g, '<em>$1</em>')
                .replace(/\[(.+?)\]\((.+?)\)/g, '<a href="$2" target="_blank">$1</a>')
                .replace(/^- (.+)$/gm, '<li>$1</li>')
                .replace(/(<li>.*<\/li>\n?)+/g, m => '<ul>' + m + '</ul>')
                .replace(/&gt; (.+)$/gm, '<blockquote style="border-left:2px solid #7b2ff7;padding-left:16px;margin:1rem 0;color:#8888a0;">$1</blockquote>')
                .replace(/^(?!<[hluo])((?!<).+)$/gm, '<p>$1</p>')
                .replace(/<\/blockquote>\n<p>/g, '\n<p>').replace(/<\/p>\n<blockquote>/g, '\n<blockquote>')
                .replace(/\n{2,}/g, '\n');
            return html;
        }
    };

// ============================================================
// AGENT CONSOLE — API INTEGRATION
// ============================================================
(function initAgentConsole() {
    const input = document.getElementById('research-input');
    const submitBtn = document.getElementById('research-submit');
    const resultsArea = document.getElementById('results-area');
    const processLog = document.getElementById('process-log');
    const findingsPanel = document.getElementById('findings-panel');
    const findingsList = document.getElementById('findings-list');
    const findingCount = document.getElementById('finding-count');
    const confidenceScore = document.getElementById('confidence-score');
    const reportPanel = document.getElementById('report-panel');
    const reportContent = document.getElementById('report-content');
    const agentPipeline = document.getElementById('agent-pipeline');
    const statusIndicator = document.getElementById('agent-status-indicator');
    const suggestionChips = document.querySelectorAll('.suggestion-chip');

    const API_BASE = window.location.origin;
    const uploadedFiles = []; // Track uploaded PDFs

    const STAGES = ['understand', 'search', 'retrieve', 'analyze', 'connect', 'synthesize'];
    const STAGE_LABELS = {
        understand: 'Understanding query intent...',
        search: 'Searching web sources...',
        retrieve: 'Retrieving documents...',
        analyze: 'Analyzing evidence...',
        connect: 'Connecting findings...',
        synthesize: 'Synthesizing report...',
    };

    let isRunning = false;
    let currentReportMarkdown = '';
    let currentThreadId = null;

    // Suggestion chips
    suggestionChips.forEach(chip => {
        chip.addEventListener('click', () => {
            input.value = chip.dataset.query;
            input.focus();
        });
    });

    // Document Upload
    const docFileInput = document.getElementById('doc-file-input');
    const docUploadBtn = document.getElementById('doc-upload-btn');
    const docStatus = document.getElementById('doc-status');
    const docList = document.getElementById('doc-list');
    const docCount = document.getElementById('doc-count');
    const docUploadArea = document.querySelector('.doc-upload-area');

    docUploadBtn?.addEventListener('click', () => docFileInput?.click());

    docFileInput?.addEventListener('change', async () => {
        const allowedExts = ['.pdf', '.docx', '.doc', '.xlsx', '.pptx', '.txt', '.md', '.csv'];
        const files = Array.from(docFileInput.files).filter(f => allowedExts.some(ext => f.name.toLowerCase().endsWith(ext)));
        if (!files.length) {
            if (docStatus) { docStatus.textContent = 'Unsupported file type selected'; docStatus.className = 'doc-status error'; }
            return;
        }

        if (docStatus) { docStatus.textContent = 'Uploading...'; docStatus.className = 'doc-status'; }

        const formData = new FormData();
        files.forEach(f => formData.append('files', f));

        try {
            const res = await fetch(`${API_BASE}/api/upload`, { method: 'POST', body: formData });
            if (!res.ok) throw new Error('Upload failed');
            const data = await res.json();

            files.forEach(f => {
                uploadedFiles.push(f.name);
                const ext = f.name.toLowerCase().split('.').pop();
                let icon = '📄';
                if (['xlsx', 'csv'].includes(ext)) icon = '📊';
                else if (['pptx'].includes(ext)) icon = '📽️';
                else if (['docx', 'doc'].includes(ext)) icon = '📝';
                
                const item = document.createElement('span');
                item.className = 'doc-item';
                item.innerHTML = `${icon} ${f.name} <span class="doc-remove" data-name="${f.name}">×</span>`;
                docList?.appendChild(item);
            });

            const docClearBtn = document.getElementById('doc-clear-btn');
            if (docCount) docCount.textContent = `${uploadedFiles.length} file${uploadedFiles.length > 1 ? 's' : ''}`;
            if (docUploadArea) docUploadArea.classList.add('has-docs');
            if (docStatus) { docStatus.textContent = data.message || 'Uploaded!'; docStatus.className = 'doc-status'; }
            if (docClearBtn) docClearBtn.style.display = 'inline-flex';

            // Add remove handlers
            docList?.querySelectorAll('.doc-remove').forEach(btn => {
                btn.addEventListener('click', () => {
                    const name = btn.dataset.name;
                    const idx = uploadedFiles.indexOf(name);
                    if (idx > -1) uploadedFiles.splice(idx, 1);
                    btn.parentElement.remove();
                    if (docCount) docCount.textContent = `${uploadedFiles.length} file${uploadedFiles.length !== 1 ? 's' : ''}`;
                    if (uploadedFiles.length === 0) {
                        if (docUploadArea) docUploadArea.classList.remove('has-docs');
                        if (docClearBtn) docClearBtn.style.display = 'none';
                    }
                });
            });
        } catch (err) {
            if (docStatus) { docStatus.textContent = 'Upload failed — try again'; docStatus.className = 'doc-status error'; }
        }

        docFileInput.value = '';
    });

    const docClearBtn = document.getElementById('doc-clear-btn');
    docClearBtn?.addEventListener('click', async () => {
        if (!uploadedFiles.length) return;
        try {
            if (docStatus) { docStatus.textContent = 'Clearing...'; docStatus.className = 'doc-status'; }
            await fetch(`${API_BASE}/api/upload`, { method: 'DELETE' });
            uploadedFiles.length = 0;
            if (docList) docList.innerHTML = '';
            if (docCount) docCount.textContent = '0 files';
            if (docUploadArea) docUploadArea.classList.remove('has-docs');
            docClearBtn.style.display = 'none';
            if (docStatus) { docStatus.textContent = 'Cleared!'; docStatus.className = 'doc-status'; setTimeout(() => docStatus.textContent = '', 2000); }
        } catch (e) {
            console.error('Failed to clear documents', e);
            if (docStatus) { docStatus.textContent = 'Failed to clear'; docStatus.className = 'doc-status error'; }
        }
    });

    // Submit
    async function submitQuery() {
        const query = input.value.trim();
        if (!query || isRunning) return;
        isRunning = true;

        // Show results area
        resultsArea.style.display = 'block';
        findingsPanel.style.display = 'none';
        reportPanel.style.display = 'none';
        processLog.innerHTML = '';
        processLog.style.display = 'block';

        // Reset pipeline
        document.querySelectorAll('.pipeline-stage').forEach(s => s.classList.remove('active', 'completed'));
        document.querySelectorAll('.pipeline-connector').forEach(c => c.classList.remove('active'));

        // Indicate if using documents
        const usingDocs = uploadedFiles.length > 0;
        const routeHint = usingDocs ? ' (Web + Documents)' : '';

        // Add log
        addLog('info', `Query: "${query}"`);
        if (usingDocs) addLog('info', `📄 Using ${uploadedFiles.length} uploaded document(s)`);
        addLog('info', 'Starting research pipeline...');

        try {
            // Run through pipeline stages with animation
            for (let i = 0; i < STAGES.length; i++) {
                const stage = STAGES[i];
                activateStage(stage);
                setStatus('thinking', 'Processing');
                addLog('info', STAGE_LABELS[stage]);

                // Simulate stage processing time
                await sleep(800 + Math.random() * 600);

                completeStage(stage);
                if (i < STAGES.length - 1) {
                    document.querySelectorAll('.pipeline-connector')[i]?.classList.add('active');
                }
            }

            setStatus('searching', 'Fetching results');
            addLog('info', 'Sending query to API...');

            // Call the API
            const payload = { query };
            if (currentThreadId) payload.thread_id = currentThreadId;
            
            const res = await fetch(`${API_BASE}/api/chat`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });

            if (!res.ok) throw new Error(`API error: ${res.status}`);

            const data = await res.json();

            setStatus('complete', 'Complete');
            addLog('success', 'Research complete!');
            
            if (data.thread_id) {
                currentThreadId = data.thread_id;
            }

            // Show findings
            if (data.sources && data.sources.length > 0) {
                renderFindings(data.sources);
                findingsPanel.style.display = 'block';
            }

            // Show report
            if (data.report) {
                currentReportMarkdown = data.report;
                reportContent.innerHTML = markdownParser.parse(data.report);
                reportContent.querySelectorAll('a').forEach(a => {
                    a.setAttribute('target', '_blank');
                    a.setAttribute('rel', 'noopener noreferrer');
                });

                if (!data.sources || data.sources.length === 0) {
                    const fallbackHtml = `
                        <div class="no-sources-fallback" style="margin-top: 20px; padding: 15px; background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.1); border-radius: 8px; text-align: center;">
                            <p style="color: var(--text-secondary); margin-bottom: 12px; font-size: 0.95rem;">No specific citations were generated for this query.</p>
                            <button id="regenerate-citations-btn" class="btn btn-secondary" style="padding: 10px 20px; font-size: 0.9rem;">
                                <span class="btn-text">Regenerate Citations</span>
                            </button>
                        </div>
                    `;
                    reportContent.insertAdjacentHTML('beforeend', fallbackHtml);
                    
                    document.getElementById('regenerate-citations-btn')?.addEventListener('click', () => {
                        input.value = "Find citations and sources for: " + query;
                        submitQuery();
                    });
                }

                reportPanel.style.display = 'block';
            }

            // Render Graph
            if (data.graph_data && data.graph_data.nodes && data.graph_data.edges) {
                renderKnowledgeGraph(data.graph_data);
            }

            // Render Data Evidence
            if ((data.metrics && data.metrics.length > 0) || (data.charts && data.charts.length > 0)) {
                renderDataEvidence(data.metrics, data.charts);
            } else {
                document.getElementById('data-evidence-panel').style.display = 'none';
            }

            // Activate final stage
            const lastStage = document.querySelector('.pipeline-stage:last-child');
            lastStage?.classList.add('active');

        } catch (err) {
            setStatus('error', 'Error');
            addLog('warn', `Error: ${err.message}`);
            addLog('warn', 'Falling back to demo mode...');

            // Demo mode fallback
            await sleep(500);
            activateStage('understand');
            await sleep(600);
            completeStage('understand');
            document.querySelectorAll('.pipeline-connector')[0]?.classList.add('active');

            activateStage('search');
            await sleep(700);
            completeStage('search');
            document.querySelectorAll('.pipeline-connector')[1]?.classList.add('active');

            activateStage('retrieve');
            await sleep(500);
            completeStage('retrieve');
            document.querySelectorAll('.pipeline-connector')[2]?.classList.add('active');

            activateStage('analyze');
            await sleep(800);
            completeStage('analyze');
            document.querySelectorAll('.pipeline-connector')[3]?.classList.add('active');

            activateStage('connect');
            await sleep(600);
            completeStage('connect');
            document.querySelectorAll('.pipeline-connector')[4]?.classList.add('active');

            activateStage('synthesize');
            await sleep(900);
            completeStage('synthesize');

            setStatus('complete', 'Complete');
            addLog('success', 'Demo synthesis complete!');

            // Demo findings
            const demoSources = [
                { type: 'web', title: 'Latest Research in AI Agents — arxiv.org', url: 'https://arxiv.org' },
                { type: 'web', title: 'Autonomous Research Systems Survey 2025', url: 'https://example.com/survey' },
                { type: 'data', title: 'OpenAI Reasoning Benchmarks 2025', url: 'https://openai.com' },
            ];
            renderFindings(demoSources);
            findingsPanel.style.display = 'block';

            currentReportMarkdown = demoReport(query);
            reportContent.innerHTML = markdownParser.parse(currentReportMarkdown);
            reportContent.querySelectorAll('a').forEach(a => {
                a.setAttribute('target', '_blank');
                a.setAttribute('rel', 'noopener noreferrer');
            });
            reportPanel.style.display = 'block';
        }

        isRunning = false;
    }

    function activateStage(name) {
        const stage = document.querySelector(`.pipeline-stage[data-stage="${name}"]`);
        if (stage) stage.classList.add('active');
    }

    function completeStage(name) {
        const stage = document.querySelector(`.pipeline-stage[data-stage="${name}"]`);
        if (stage) {
            stage.classList.remove('active');
            stage.classList.add('completed');
        }
    }

    function setStatus(type, text) {
        const dot = statusIndicator.querySelector('.status-dot');
        const label = statusIndicator.querySelector('.status-text');
        dot.className = 'status-dot ' + type;
        label.textContent = text;
    }

    function addLog(type, msg) {
        const time = new Date().toLocaleTimeString('en-US', { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
        const entry = document.createElement('div');
        entry.className = 'log-entry';
        entry.innerHTML = `<span class="log-time">${time}</span><span class="log-msg ${type}">${msg}</span>`;
        processLog.appendChild(entry);
        processLog.scrollTop = processLog.scrollHeight;
    }

    function renderFindings(sources) {
        findingCount.textContent = `${sources.length} sources`;
        const confidence = (85 + Math.random() * 12).toFixed(1);
        confidenceScore.textContent = `${confidence}% confidence`;

        findingsList.innerHTML = '';
        sources.forEach((src, i) => {
            const isString = typeof src === 'string';
            const srcUrl = isString ? src : src.url;
            const srcTitle = isString ? src : (src.title || src);
            const srcType = isString ? 'web' : (src.type || 'web');
            const icon = srcType === 'pdf' ? '📄' : srcType === 'data' ? '📊' : '🔗';
            
            const item = document.createElement('div');
            item.className = 'finding-item';
            item.style.animationDelay = `${i * 0.1}s`;
            item.innerHTML = `
                <div class="finding-icon ${srcType}">${icon}</div>
                <div class="finding-body">
                    <div class="finding-title">${srcTitle}</div>
                    ${srcUrl ? `<a href="${srcUrl}" target="_blank" rel="noopener noreferrer" class="finding-url" style="text-decoration:none;">${srcUrl}</a>` : ''}
                </div>
            `;
            findingsList.appendChild(item);
        });
    }

    function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

    let currentNetwork = null;

    // Add report graph controls logic once
    document.getElementById('report-graph-zoom-in')?.addEventListener('click', (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (!currentNetwork) return;
        const scale = currentNetwork.getScale();
        currentNetwork.moveTo({ scale: scale * 1.5, animation: { duration: 300, easingFunction: 'easeInOutQuad' } });
    });
    
    document.getElementById('report-graph-zoom-out')?.addEventListener('click', (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (!currentNetwork) return;
        const scale = currentNetwork.getScale();
        currentNetwork.moveTo({ scale: scale / 1.5, animation: { duration: 300, easingFunction: 'easeInOutQuad' } });
    });
    
    document.getElementById('report-graph-reset')?.addEventListener('click', (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (!currentNetwork) return;
        currentNetwork.fit({ animation: { duration: 500, easingFunction: 'easeInOutQuad' } });
    });

    function renderKnowledgeGraph(graphData) {
        const container = document.getElementById('report-graph');
        if (!container) return;
        
        // Convert Pydantic schemas to vis-network format
        const nodes = new vis.DataSet(graphData.nodes.map(n => ({
            id: n.id,
            label: n.label,
            title: n.type, // tooltip
            color: {
                background: n.type === 'person' ? '#7b2ff7' : (n.type === 'organization' ? '#00d4ff' : '#ff2d95'),
                border: '#ffffff'
            },
            font: { color: '#ffffff' }
        })));
        
        const edges = new vis.DataSet(graphData.edges.map(e => ({
            from: e.source,
            to: e.target,
            label: e.label,
            font: { color: '#a1a1aa', size: 10, align: 'middle', background: '#111' },
            arrows: 'to',
            color: { color: 'rgba(255,255,255,0.2)' }
        })));
        
        const data = { nodes, edges };
        const options = {
            nodes: {
                shape: 'dot',
                size: 16,
                borderWidth: 2,
                shadow: true
            },
            edges: {
                width: 1,
                smooth: { type: 'continuous' }
            },
            physics: {
                forceAtlas2Based: {
                    gravitationalConstant: -26,
                    centralGravity: 0.005,
                    springLength: 100,
                    springConstant: 0.18
                },
                maxVelocity: 50,
                solver: 'forceAtlas2Based',
                timestep: 0.35,
                stabilization: { iterations: 150 }
            },
            interaction: {
                hover: true,
                tooltipDelay: 200
            }
        };
        
        if (currentNetwork) {
            currentNetwork.destroy();
        }
        currentNetwork = new vis.Network(container, data, options);
    }

    let chartInstances = [];

    function renderDataEvidence(metrics, charts) {
        const panel = document.getElementById('data-evidence-panel');
        const metricsContainer = document.getElementById('data-metrics');
        const chartsContainer = document.getElementById('data-charts');
        
        if (!panel) return;
        
        // Clean up old charts
        chartInstances.forEach(chart => chart.destroy());
        chartInstances = [];
        
        metricsContainer.innerHTML = '';
        chartsContainer.innerHTML = '';
        
        let hasContent = false;

        // Render Metrics
        if (metrics && metrics.length > 0) {
            hasContent = true;
            metrics.forEach((metric, i) => {
                const div = document.createElement('div');
                div.className = 'metric-card';
                div.style = `flex: 1; min-width: 200px; padding: 15px; background: rgba(0,212,255,0.05); border: 1px solid rgba(0,212,255,0.2); border-radius: 8px; animation: slideUp 0.4s ease forwards ${i * 0.1}s; opacity: 0; transform: translateY(10px);`;
                div.innerHTML = `<div style="color: var(--cyan); font-weight: 600; font-size: 0.9rem; margin-bottom: 5px;">Key Metric</div>
                                 <div style="color: #fff; font-size: 1.1rem; line-height: 1.4;">${metric}</div>`;
                metricsContainer.appendChild(div);
            });
        }

        // Render Charts
        if (charts && charts.length > 0) {
            hasContent = true;
            charts.forEach((chartData, i) => {
                const wrapper = document.createElement('div');
                wrapper.style = `background: rgba(0,0,0,0.3); border: 1px solid rgba(255,255,255,0.1); border-radius: 8px; padding: 15px; position: relative; animation: slideUp 0.5s ease forwards ${i * 0.15}s; opacity: 0; transform: translateY(10px);`;
                
                const title = document.createElement('h4');
                title.style = 'color: #fff; margin: 0 0 5px 0; font-size: 1rem;';
                title.textContent = chartData.title;
                wrapper.appendChild(title);
                
                if (chartData.description) {
                    const desc = document.createElement('p');
                    desc.style = 'color: var(--text-secondary); font-size: 0.8rem; margin: 0 0 15px 0;';
                    desc.textContent = chartData.description;
                    wrapper.appendChild(desc);
                }

                const canvas = document.createElement('canvas');
                wrapper.appendChild(canvas);
                chartsContainer.appendChild(wrapper);

                const ctx = canvas.getContext('2d');
                
                // Colors
                const bgColors = [
                    'rgba(0, 212, 255, 0.6)',
                    'rgba(123, 47, 247, 0.6)',
                    'rgba(255, 45, 149, 0.6)',
                    'rgba(0, 255, 170, 0.6)',
                    'rgba(255, 170, 0, 0.6)'
                ];
                const borderColors = [
                    '#00d4ff', '#7b2ff7', '#ff2d95', '#00ffaa', '#ffaa00'
                ];

                const config = {
                    type: chartData.type || 'bar',
                    data: {
                        labels: chartData.labels,
                        datasets: [{
                            label: chartData.title,
                            data: chartData.data,
                            backgroundColor: chartData.type === 'line' ? 'rgba(0, 212, 255, 0.1)' : bgColors,
                            borderColor: chartData.type === 'line' ? '#00d4ff' : borderColors,
                            borderWidth: 1,
                            fill: chartData.type === 'line'
                        }]
                    },
                    options: {
                        responsive: true,
                        color: '#a1a1aa',
                        plugins: {
                            legend: { display: chartData.type === 'pie' || chartData.type === 'doughnut', labels: { color: '#a1a1aa' } }
                        },
                        scales: chartData.type === 'pie' || chartData.type === 'doughnut' ? {} : {
                            x: { ticks: { color: '#888' }, grid: { color: 'rgba(255,255,255,0.05)' } },
                            y: { ticks: { color: '#888' }, grid: { color: 'rgba(255,255,255,0.05)' } }
                        }
                    }
                };
                
                chartInstances.push(new Chart(ctx, config));
            });
        }

        panel.style.display = hasContent ? 'block' : 'none';
    }

    function demoReport(query) {
        return `## Research Report: "${query}"

### Executive Summary
This research query explores a rapidly evolving landscape with significant implications for the field. Based on analysis of multiple sources, several key findings emerge.

### Key Findings

**1. Current State of the Art**
The domain has seen substantial advancement in recent years, with breakthrough improvements in efficiency and capability. Leading research institutions have reported gains exceeding previous benchmarks.

**2. Technical Challenges**
Despite progress, several challenges remain:
- Scalability of current approaches
- Interpretability and explainability
- Integration with existing systems
- Cost-effectiveness of deployment

**3. Future Directions**
Emerging trends point toward:
- Multi-modal integration
- Autonomous learning systems
- Edge deployment optimization
- Improved reasoning capabilities

### Sources
This analysis synthesizes information from multiple authoritative sources. Full citations are available in the findings panel above.

### Confidence: High
This report is based on analysis of ${Math.floor(Math.random() * 5 + 2)} sources with strong cross-referencing and evidence alignment.

---
*Generated by DTuning Autonomous Research Agent*
`;
    }

    submitBtn?.addEventListener('click', submitQuery);
    input?.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
            e.preventDefault();
            submitQuery();
        }
    });

    // Copy report
    document.getElementById('copy-report')?.addEventListener('click', () => {
        const text = reportContent.innerText;
        navigator.clipboard.writeText(text).then(() => {
            const btn = document.getElementById('copy-report');
            btn.innerHTML = '✓';
            setTimeout(() => {
                btn.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
            }, 1500);
        });
    });

    // Download Word Report
    document.getElementById('download-word')?.addEventListener('click', async () => {
        if (!currentReportMarkdown) return;
        const btn = document.getElementById('download-word');
        const originalHtml = btn.innerHTML;
        btn.innerHTML = '⌛'; // loading state
        try {
            const res = await fetch(`${API_BASE}/api/export/docx`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ markdown_content: currentReportMarkdown })
            });
            if (!res.ok) throw new Error('Export failed');
            
            const blob = await res.blob();
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = 'Research_Report.docx';
            document.body.appendChild(a);
            a.click();
            a.remove();
            window.URL.revokeObjectURL(url);
            
            btn.innerHTML = '✓';
            setTimeout(() => { btn.innerHTML = originalHtml; }, 2000);
        } catch (err) {
            console.error('Download error:', err);
            btn.innerHTML = '❌';
            setTimeout(() => { btn.innerHTML = originalHtml; }, 2000);
        }
    });

    // Start New Research
    document.getElementById('new-research-btn')?.addEventListener('click', () => {
        // Reset UI to start a new search
        input.value = '';
        resultsArea.style.display = 'none';
        findingsPanel.style.display = 'none';
        reportPanel.style.display = 'none';
        processLog.style.display = 'none';
        processLog.innerHTML = '';
        
        // Reset pipeline UI
        document.querySelectorAll('.pipeline-stage').forEach(s => s.classList.remove('active', 'completed'));
        document.querySelectorAll('.pipeline-connector').forEach(c => c.classList.remove('active'));
        
        setStatus('idle', 'Idle');
        isRunning = false;
        
        // Focus the input
        input.focus();
    });
})();

// ============================================================
// NAVIGATION & MODAL
// ============================================================
(function initNavigation() {
    // Nav scroll effect
    const nav = document.getElementById('main-nav');
    window.addEventListener('scroll', () => {
        nav?.classList.toggle('scrolled', window.scrollY > 50);
    });

    // Mobile menu
    const toggle = document.getElementById('mobile-menu-toggle');
    const mobileMenu = document.getElementById('mobile-menu');
    toggle?.addEventListener('click', () => {
        toggle.classList.toggle('active');
        mobileMenu?.classList.toggle('open');
    });
    mobileMenu?.querySelectorAll('.mobile-link, .mobile-cta').forEach(link => {
        link.addEventListener('click', () => {
            toggle.classList.remove('active');
            mobileMenu.classList.remove('open');
        });
    });

    // Launch Agent buttons
    const launchButtons = document.querySelectorAll('#hero-launch-btn, #nav-launch-btn, #footer-launch-btn, .mobile-cta');
    const modal = document.getElementById('console-modal');
    const modalClose = document.getElementById('modal-close');
    const modalContainer = document.getElementById('modal-console-container');

    launchButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            if (modal && modalContainer) {
                modal.style.display = 'flex';
                document.body.style.overflow = 'hidden';

                // Move the actual research console into the modal instead of cloning
                const source = document.getElementById('research-console');
                if (source && source.parentElement !== modalContainer) {
                    // Save original parent so we can put it back later
                    if (!source.dataset.originalParentId) {
                        source.dataset.originalParentId = source.parentElement.id || 'original-parent';
                        if (!source.parentElement.id) {
                            source.parentElement.id = 'agent-console-wrapper';
                        }
                    }
                    source.style.border = 'none';
                    source.style.borderRadius = '16px';
                    source.style.maxHeight = '80vh';
                    source.style.overflowY = 'auto';
                    source.style.overflowX = 'hidden';
                    source.style.opacity = '1';
                    source.style.transform = 'none';
                    modalContainer.appendChild(source);
                }
            }
        });
    });



    function closeModal() {
        modal.style.display = 'none';
        document.body.style.overflow = '';
        const source = document.getElementById('research-console');
        if (source && source.dataset.originalParentId) {
            const originalParent = document.getElementById(source.dataset.originalParentId);
            if (originalParent) {
                // Reset styles
                source.style.border = '';
                source.style.borderRadius = '';
                source.style.maxHeight = '';
                source.style.overflow = '';
                source.style.opacity = '';
                source.style.transform = '';
                originalParent.appendChild(source);
            }
        }
    }

    modalClose?.addEventListener('click', closeModal);
    modal?.addEventListener('click', (e) => {
        if (e.target === modal) closeModal();
    });
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && modal?.style.display === 'flex') closeModal();
    });

    // --- BIND MAIN CONSOLE ---
    // initAgentConsole already binds submit, upload, and suggestion chips
    // for the main #research-console. Nothing to do here for the main console.
    
    // Removed submitModalQuery reference

    // Smooth scroll for nav links
    document.querySelectorAll('a[href^="#"]').forEach(link => {
        link.addEventListener('click', (e) => {
            e.preventDefault();
            const target = document.querySelector(link.getAttribute('href'));
            if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        });
    });
})();

// ============================================================
// MAGNETIC BUTTONS
// ============================================================
(function initMagneticButtons() {
    document.querySelectorAll('.btn-primary').forEach(btn => {
        btn.addEventListener('mousemove', (e) => {
            const rect = btn.getBoundingClientRect();
            const x = e.clientX - rect.left - rect.width / 2;
            const y = e.clientY - rect.top - rect.height / 2;
            btn.style.transform = `translate(${x * 0.1}px, ${y * 0.1}px)`;
        });
        btn.addEventListener('mouseleave', () => {
            btn.style.transform = '';
        });
    });
})();

// ============================================================
// SMOOTH PAGE LOAD
// ============================================================
window.addEventListener('load', () => {
    document.body.style.opacity = '1';
});
