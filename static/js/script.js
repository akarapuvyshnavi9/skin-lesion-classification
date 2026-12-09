
const form = document.getElementById("predictionForm");
const imageInput = document.getElementById("imageInput");
const preview = document.getElementById("preview");
const uploadText = document.getElementById("uploadText");
const predictButton = document.getElementById("predictButton");

const placeholder = document.getElementById("placeholder");
const loading = document.getElementById("loading");
const results = document.getElementById("results");
const errorMessage = document.getElementById("errorMessage");

let previewURL = null;

// Image preview

imageInput.addEventListener("change", function () {

    errorMessage.textContent = "";
    results.hidden = true;
    placeholder.hidden = false;

    const file = this.files[0];

    if (previewURL) {
        URL.revokeObjectURL(previewURL);
        previewURL = null;
    }

    preview.hidden = true;
    uploadText.hidden = false;

    if (!file) return;

    if (file.size > 10 * 1024 * 1024) {

        errorMessage.textContent =
            "Please select an image smaller than 10 MB.";

        imageInput.value = "";
        return;
    }

    previewURL = URL.createObjectURL(file);

    preview.src = previewURL;
    preview.hidden = false;
    uploadText.hidden = true;
});

// Send image to Flask

form.addEventListener("submit", async function (event) {

    event.preventDefault();

    errorMessage.textContent = "";

    if (!imageInput.files.length) {

        errorMessage.textContent =
            "Please select an image first.";

        return;
    }

    const formData = new FormData(form);

    predictButton.disabled = true;
    predictButton.textContent = "Analyzing...";

    imageInput.disabled = true;
    document.getElementById("model").disabled = true;

    placeholder.hidden = true;
    results.hidden = true;
    loading.hidden = false;

    try {

        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed.");
        }

        document.getElementById("prediction").textContent =
            data.prediction;

        document.getElementById("modelName").textContent =
            "Model: " + data.model;

        document.getElementById("confidence").textContent =
            data.confidence.toFixed(2) + "%";

        document.getElementById("disclaimer").textContent =
            data.disclaimer;

        const probabilityContainer =
            document.getElementById("probabilities");

        probabilityContainer.replaceChildren();

        data.probabilities.forEach(function (item) {

            const row = document.createElement("div");
            row.className = "probability-row";

            const label = document.createElement("div");
            label.className = "probability-label";

            const name = document.createElement("span");
            name.textContent = item.name;

            const percentage = document.createElement("span");
            percentage.textContent =
                item.probability.toFixed(2) + "%";

            label.append(name, percentage);

            const bar = document.createElement("div");
            bar.className = "bar";

            const fill = document.createElement("div");
            fill.className = "bar-fill";

            fill.style.width =
                Math.max(0, Math.min(100, item.probability)) + "%";

            bar.appendChild(fill);
            row.append(label, bar);
            probabilityContainer.appendChild(row);

        });

        results.hidden = false;

    } catch (error) {

        errorMessage.textContent = error.message;
        placeholder.hidden = false;

    } finally {

        loading.hidden = true;
        predictButton.disabled = false;
        predictButton.textContent = "Classify Image";

        imageInput.disabled = false;
        document.getElementById("model").disabled = false;
    }

});
