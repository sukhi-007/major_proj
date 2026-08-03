// ===============================
// FLWCO Federated Learning Simulation
// ===============================

const hospitals = [
    {
        card: document.getElementById("hospital1"),
        status: document.getElementById("status1"),
        name: "Hospital 1"
    },
    {
        card: document.getElementById("hospital2"),
        status: document.getElementById("status2"),
        name: "Hospital 2"
    },
    {
        card: document.getElementById("hospital3"),
        status: document.getElementById("status3"),
        name: "Hospital 3"
    },
    {
        card: document.getElementById("hospital4"),
        status: document.getElementById("status4"),
        name: "Hospital 4"
    }
];

const server = document.getElementById("server");
const serverStatus = document.getElementById("serverStatus");

const progress = document.getElementById("progress");
const roundText = document.getElementById("round");

const logDiv = document.getElementById("log");

const rf = document.getElementById("rf");
const ada = document.getElementById("ada");
const gb = document.getElementById("gb");
const xgb = document.getElementById("xgb");
const mlp = document.getElementById("mlp");

let round = 1;

function sleep(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

function log(message) {

    const p = document.createElement("p");

    p.innerHTML = "✔ " + message;

    p.style.marginBottom = "8px";

    logDiv.appendChild(p);

    logDiv.scrollTop = logDiv.scrollHeight;

}

async function runSimulation() {

    while (round <= 10) {

        progress.value = round;

        roundText.innerHTML = round;

        log("<b>Communication Round " + round + "</b>");

        //------------------------------------------
        // Hospitals
        //------------------------------------------

        for (let h of hospitals) {

            h.card.classList.add("active");

            h.status.innerHTML = "Running Local Models";

            log(h.name + " started local inference.");

            await sleep(900);

            h.status.innerHTML = "Prediction Complete";

            log(h.name + " completed prediction.");

            await sleep(400);

            h.card.classList.remove("active");

        }

        //------------------------------------------
        // Server
        //------------------------------------------

        server.style.background = "#1565C0";

        serverStatus.innerHTML = "Receiving Local Predictions";

        log("Federated Server received predictions.");

        await sleep(1200);

        serverStatus.innerHTML = "FedAvg Aggregation";

        log("FedAvg aggregation completed.");

        await sleep(1000);

        serverStatus.innerHTML = "Updating Global Models";

        log("Global models updated.");

        //------------------------------------------
        // Fake Weight Animation
        //------------------------------------------

        rf.innerHTML = (16 + Math.random() * 3).toFixed(1) + "%";

        ada.innerHTML = (13 + Math.random() * 3).toFixed(1) + "%";

        gb.innerHTML = (28 + Math.random() * 5).toFixed(1) + "%";

        xgb.innerHTML = (32 + Math.random() * 5).toFixed(1) + "%";

        mlp.innerHTML = (2 + Math.random() * 2).toFixed(1) + "%";

        await sleep(1500);

        server.style.background = "#2E7D32";

        serverStatus.innerHTML = "Waiting";

        round++;

    }

    log("<b>Simulation Finished.</b>");

    log("Generating final prediction...");

    await sleep(2000);

    window.location.href = "/result";

}

window.onload = runSimulation;