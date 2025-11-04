// Obtener elementos del HTML
const video = document.getElementById('webcam');
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const loadingMessage = document.getElementById('loading-message');

// --- Constantes del Modelo ---
const MODEL_PATH = './best_web_model/model.json';
const INPUT_WIDTH = 640;
const INPUT_HEIGHT = 640;
const CLASSES = ['Celular', 'PC Mouse']; // Asegúrate que el orden es correcto

let model = null;

// 1. Función para cargar el modelo (sin cambios)
async function loadModel() {
    try {
        const loadedModel = await tf.loadGraphModel(MODEL_PATH);
        // Calentar el modelo
        const dummyInput = tf.randomNormal([1, INPUT_HEIGHT, INPUT_WIDTH, 3]);
        await loadedModel.executeAsync(dummyInput);
        tf.dispose(dummyInput);
        loadingMessage.innerText = "Modelo cargado. Iniciando cámara...";
        return loadedModel;
    } catch (error) {
        console.error("Error al cargar el modelo:", error);
        loadingMessage.innerText = "Error al cargar el modelo.";
    }
}

// 2. Función para iniciar la cámara (sin cambios)
async function startWebcam() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: {
                width: { ideal: 640 },
                height: { ideal: 480 },
                facingMode: 'environment'
            },
            audio: false
        });
        video.srcObject = stream;
        video.onloadedmetadata = () => {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            loadingMessage.innerText = "Cámara lista. ¡Detectando!";
            detectFrame();
        };
    } catch (error) {
        console.error("Error al acceder a la cámara:", error);
        loadingMessage.innerText = "Error al acceder a la cámara.";
    }
}

// 3. Función principal de detección (sin cambios)
async function detectFrame() {
    if (!model) {
        requestAnimationFrame(detectFrame);
        return;
    }

    tf.engine().startScope();

    const inputTensor = tf.browser.fromPixels(video);
    // Pre-procesamiento
    const resizedTensor = tf.image.resizeBilinear(inputTensor, [INPUT_HEIGHT, INPUT_WIDTH]);
    const normalizedTensor = resizedTensor.div(255.0);
    const batchedTensor = normalizedTensor.expandDims(0); // Shape: [1, 640, 640, 3]

    // Ejecutar la inferencia
    const outputTensor = await model.executeAsync(batchedTensor);

    // Post-procesamiento
    const [boxes, scores, class_ids] = await processOutput(outputTensor.squeeze(0).transpose([1, 0]));

    // Dibujar
    drawDetections(boxes, scores, class_ids);

    // Limpiar memoria
    tf.dispose([inputTensor, resizedTensor, normalizedTensor, batchedTensor, outputTensor]);

    tf.engine().endScope();
    requestAnimationFrame(detectFrame);
}

// 4. Función para procesar la salida cruda de YOLOv8
// ¡¡FUNCIÓN CORREGIDA para el error 'rank 3'!!
async function processOutput(output) {
    // output tiene forma [8400, 6] (4 box + 2 clases)

    const CONF_THRESHOLD = 0.4; // Umbral de confianza
    const IOU_THRESHOLD = 0.45; // Umbral NMS

    const boxes_tensor = output.slice([0, 0], [-1, 4]); // [8400, 4]
    const scores_tensor = output.slice([0, 4], [-1, -1]); // [8400, 2]

    // --- LÍNEA DE DEPURACIÓN ---
    // (La dejaremos por ahora para estar seguros)
    const maxScore = scores_tensor.max().dataSync()[0];
    console.log("Puntuación MÁXIMA (antes de NMS):", maxScore);
    // ---------------------------

    // --- ¡¡AQUÍ ESTÁ LA CORRECCIÓN!! ---
    // Convertir cajas de [x_center, y_center, w, h] a [y1, x1, y2, x2]

    // 1. Dividir [8400, 4] en 4 tensores de [8400, 1]
    const [x_center, y_center, w, h] = boxes_tensor.split(4, 1);

    // 2. Calcular coordenadas
    const y1 = y_center.sub(h.div(2));
    const x1 = x_center.sub(w.div(2));
    const y2 = y_center.add(h.div(2));
    const x2 = x_center.add(w.div(2));

    // 3. Unir los 4 tensores [8400, 1] de vuelta en [8400, 4]
    const nmsBoxes = tf.concat([y1, x1, y2, x2], 1);
    // ¡'nmsBoxes' AHORA SÍ es un tensor 2D!
    // --- FIN DE LA CORRECCIÓN ---

    tf.dispose([x_center, y_center, w, h, boxes_tensor]); // Limpiar tensores intermedios

    let finalBoxes = [];
    let finalScores = [];
    let finalClassIds = [];

    // Iterar por cada CLASE y aplicar NMS
    for (let i = 0; i < CLASSES.length; i++) {
        const classScores = scores_tensor.slice([0, i], [-1, 1]).squeeze();

        // Ahora esto SÍ funcionará porque nmsBoxes es 2D
        const {selectedIndices, selectedScores} = await tf.image.nonMaxSuppressionWithScoreAsync(
            nmsBoxes,                 // [8400, 4]
            classScores,              // [8400]
            50,                       // maxOutputSize
            IOU_THRESHOLD,            // iouThreshold
            CONF_THRESHOLD            // scoreThreshold
        );

        if (selectedIndices.shape[0] > 0) {
            const selectedBoxes_data = await nmsBoxes.gather(selectedIndices).array();
            const selectedScores_data = await selectedScores.array();

            for (let j = 0; j < selectedBoxes_data.length; j++) {
                finalBoxes.push(selectedBoxes_data[j]);
                finalScores.push(selectedScores_data[j]);
                finalClassIds.push(i);
            }
        }

        tf.dispose([classScores, selectedIndices, selectedScores]);
    }

    tf.dispose([scores_tensor, nmsBoxes]);

    return [finalBoxes, finalScores, finalClassIds];
}


// 5. Función para dibujar las cajas (sin cambios)
function drawDetections(boxes, scores, class_ids) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Factores de escala
    const x_factor = canvas.width / INPUT_WIDTH;
    const y_factor = canvas.height / INPUT_HEIGHT;

    for (let i = 0; i < boxes.length; i++) {
        const [y1_640, x1_640, y2_640, x2_640] = boxes[i];

        // Escalar coordenadas
        const x1 = x1_640 * x_factor;
        const y1 = y1_640 * y_factor;
        const x2 = x2_640 * x_factor;
        const y2 = y2_640 * y_factor;

        const score = scores[i];
        const classId = class_ids[i];
        const label = `${CLASSES[classId]} (${(score * 100).toFixed(1)}%)`;
        const color = "#00FF00";

        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

        ctx.fillStyle = color;
        ctx.font = '18px Arial';
        const textWidth = ctx.measureText(label).width;
        ctx.fillRect(x1 - 1, y1 - 20, textWidth + 4, 22);

        ctx.fillStyle = 'black';
        ctx.fillText(label, x1 + 1, y1 - 5);
    }
}

// --- Iniciar todo --- (sin cambios)
loadModel().then((loadedModel) => {
    if (loadedModel) {
        model = loadedModel;
        startWebcam();
    }
});

