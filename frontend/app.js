const API = "http://127.0.0.1:8000";

let coxChart = null;
let lstmChart = null;


// =====================================
// API HEALTH CHECK
// =====================================

async function checkHealth() {

    try {

        const response = await fetch(`${API}/health`);

        if (!response.ok) {
            throw new Error("API unavailable");
        }

        const data = await response.json();

        document.getElementById("apiStatus").textContent = "Online";

        document.getElementById("coxStatus").textContent =
            data.models.coxph ? "Available" : "Unavailable";

        document.getElementById("lstmStatus").textContent =
            data.models.lstm ? "Available" : "Unavailable";

        document.getElementById("ragStatus").textContent =
            data.models.rag ? "Available" : "Unavailable";

        document.getElementById("deviceStatus").textContent =
            data.device.toUpperCase();

        document.getElementById("systemStatus").textContent = "API Connected";

        document.getElementById("statusDot").style.background = "#16a34a";

    } catch (error) {

        document.getElementById("apiStatus").textContent = "Offline";
        document.getElementById("systemStatus").textContent = "API Disconnected";
        document.getElementById("statusDot").style.background = "#dc2626";

    }
}


// =====================================
// COXPH PREDICTION
// =====================================

async function runCoxPH() {

    const message = document.getElementById("coxMessage");

    try {

        const features = JSON.parse(
            document.getElementById("coxFeatures").value
        );

        if (Object.keys(features).length !== 90) {
            throw new Error("Please provide exactly 90 features.");
        }

        for (let i = 0; i < 90; i++) {

            const key = `x${String(i).padStart(3, "0")}`;

            if (
                typeof features[key] !== "number" ||
                !Number.isFinite(features[key])
            ) {
                throw new Error(`Invalid or missing feature: ${key}`);
            }
        }

        message.textContent = "Running CoxPH prediction...";

        const response = await fetch(`${API}/predict/coxph`, {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({

                patient_id: document.getElementById("coxPatient").value,

                features: features

            })

        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(JSON.stringify(data.detail));
        }

        message.textContent = "CoxPH prediction completed.";

        const horizons = Object.keys(data.predictions);

        const risks = horizons.map(
            h => data.predictions[h].death_risk * 100
        );

        if (coxChart) {
            coxChart.destroy();
        }

        coxChart = new Chart(
            document.getElementById("coxChart"),
            {
                type: "line",

                data: {
                    labels: horizons,

                    datasets: [{
                        label: "Estimated event risk (%)",

                        data: risks,

                        borderWidth: 3,

                        tension: 0.3
                    }]
                },

                options: {
                    responsive: true,

                    maintainAspectRatio: false,

                    scales: {
                        y: {
                            min: 0,
                            max: 100
                        }
                    }
                }
            }
        );

        document.getElementById("coxResults").innerHTML = `
            <div class="result-box">
                <h3>CoxPH Results</h3>
                Relative risk score: ${data.relative_risk_score.toFixed(4)}
                <br>
                ${horizons.map(h => `
                    <p>
                        ${h}: 
                        Survival ${(
                            data.predictions[h].survival_probability * 100
                        ).toFixed(2)}% |
                        Event risk ${(
                            data.predictions[h].death_risk * 100
                        ).toFixed(2)}%
                    </p>
                `).join("")}
                <br>
                Research only — not clinically validated.
            </div>
        `;

    } catch (error) {

        message.textContent = "Error: " + error.message;

    }
}


// =====================================
// LSTM PREDICTION
// =====================================

async function runLSTM() {

    const message = document.getElementById("lstmMessage");

    try {

        const sequence = JSON.parse(
            document.getElementById("lstmSequence").value
        );

        if (
            !Array.isArray(sequence) ||
            sequence.length !== 24 ||
            sequence.some(row =>
                !Array.isArray(row) ||
                row.length !== 14 ||
                row.some(v => typeof v !== "number" || !Number.isFinite(v))
            )
        ) {
            throw new Error("Expected 24 rows, each containing 14 numeric values.");
        }

        message.textContent = "Running LSTM prediction...";

        const response = await fetch(`${API}/predict/lstm`, {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({

                patient_id: document.getElementById("lstmPatient").value,

                sequence: sequence

            })

        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(JSON.stringify(data.detail));
        }

        message.textContent = "LSTM prediction completed.";

        const labels = data.predictions.map(
            p => `${p.bin}`
        );

        const survival = data.predictions.map(
            p => p.survival_probability * 100
        );

        if (lstmChart) {
            lstmChart.destroy();
        }

        lstmChart = new Chart(
            document.getElementById("lstmChart"),
            {
                type: "line",

                data: {
                    labels: labels,

                    datasets: [{
                        label: "Survival probability (%)",

                        data: survival,

                        borderWidth: 3,

                        tension: 0.3
                    }]
                },

                options: {
                    responsive: true,

                    maintainAspectRatio: false,

                    scales: {
                        y: {
                            min: 0,
                            max: 100
                        }
                    }
                }
            }
        );

        document.getElementById("lstmResults").innerHTML = `
            <div class="result-box">
                <h3>LSTM Results</h3>
                Final event risk:
                ${(data.relative_risk_score * 100).toFixed(2)}%
                <br>
                Device: ${data.device}
                <br>
                Research only — exploratory model.
            </div>
        `;

    } catch (error) {

        message.textContent = "Error: " + error.message;

    }
}


// =====================================
// CLINICAL RAG
// =====================================

async function runRAG() {

    const message = document.getElementById("ragMessage");

    try {

        const riskFactors = JSON.parse(
            document.getElementById("ragFactors").value
        );

        message.textContent = "Retrieving clinical guideline evidence...";

        const response = await fetch(`${API}/clinical/explain`, {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({

                patient_id: document.getElementById("ragPatient").value,

                risk_factors: riskFactors,

                clinical_question: document.getElementById("ragQuestion").value

            })

        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(JSON.stringify(data.detail));
        }

        message.textContent = "Clinical retrieval completed.";

        const evidence = data.evidence || [];

        document.getElementById("ragResults").innerHTML = `

            <div class="result-box">

                <h3>Retrieval Status: ${data.status}</h3>

                ${evidence.map((item, index) => `

                    <div class="evidence">

                        <strong>Evidence ${index + 1}</strong>

                        <p>${escapeHTML(item.text)}</p>

                        <small>
                            Source: ${escapeHTML(item.citation || "Citation unavailable")}
                        </small>

                        <br>

                        <small>
                            Relevance score:
                            ${Number(item.relevance_score).toFixed(3)}
                        </small>

                    </div>

                `).join("")}

                <p style="margin-top:20px">
                    ${escapeHTML(data.warning || "Research use only.")}
                </p>

            </div>

        `;

    } catch (error) {

        message.textContent = "Error: " + error.message;

    }
}


// =====================================
// SAFE HTML DISPLAY
// =====================================

function escapeHTML(value) {

    return String(value).replace(/[&<>"']/g, char => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#039;"
    })[char]);

}


// =====================================
// INITIALIZE
// =====================================

checkHealth();

setInterval(checkHealth, 15000);