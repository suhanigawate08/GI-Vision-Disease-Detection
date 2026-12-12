/**
 * EndoVision AI — Client-Side JavaScript
 * Handles: drag-and-drop upload, image preview, AJAX prediction, animated results
 */

document.addEventListener("DOMContentLoaded", () => {
    // ── Navbar scroll effect ──
    const navbar = document.getElementById("navbar");
    if (navbar) {
        window.addEventListener("scroll", () => {
            navbar.classList.toggle("scrolled", window.scrollY > 40);
        });
    }

    // ── Mobile nav toggle ──
    const navToggle = document.getElementById("navToggle");
    const navLinks = document.getElementById("navLinks");
    if (navToggle && navLinks) {
        navToggle.addEventListener("click", () => {
            navLinks.classList.toggle("open");
        });
    }

    // ── Predict page logic ──
    const dropZone = document.getElementById("dropZone");
    const fileInput = document.getElementById("fileInput");
    const previewImage = document.getElementById("previewImage");
    const dropContent = document.getElementById("dropContent");
    const uploadActions = document.getElementById("uploadActions");
    const clearBtn = document.getElementById("clearBtn");
    const predictForm = document.getElementById("predictForm");
    const resultsSection = document.getElementById("resultsSection");

    if (!dropZone) return; // Not on predict page

    // ── Click to browse ──
    dropZone.addEventListener("click", () => fileInput.click());

    // ── Drag and Drop ──
    ["dragenter", "dragover"].forEach(event => {
        dropZone.addEventListener(event, (e) => {
            e.preventDefault();
            dropZone.classList.add("drag-over");
        });
    });

    ["dragleave", "drop"].forEach(event => {
        dropZone.addEventListener(event, (e) => {
            e.preventDefault();
            dropZone.classList.remove("drag-over");
        });
    });

    dropZone.addEventListener("drop", (e) => {
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            fileInput.files = files;
            showPreview(files[0]);
        }
    });

    // ── File input change ──
    fileInput.addEventListener("change", () => {
        if (fileInput.files.length > 0) {
            showPreview(fileInput.files[0]);
        }
    });

    // ── Show preview ──
    function showPreview(file) {
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImage.src = e.target.result;
            previewImage.style.display = "block";
            dropContent.style.display = "none";
            uploadActions.style.display = "flex";
        };
        reader.readAsDataURL(file);
    }

    // ── Clear ──
    if (clearBtn) {
        clearBtn.addEventListener("click", () => {
            fileInput.value = "";
            previewImage.style.display = "none";
            previewImage.src = "";
            dropContent.style.display = "block";
            uploadActions.style.display = "none";
            resultsSection.style.display = "none";
        });
    }

    // ── Form submission ──
    if (predictForm) {
        predictForm.addEventListener("submit", async (e) => {
            e.preventDefault();

            if (!fileInput.files || fileInput.files.length === 0) {
                alert("Please select an image first.");
                return;
            }

            const formData = new FormData();
            formData.append("file", fileInput.files[0]);

            // Show loading
            resultsSection.style.display = "block";
            const loadingOverlay = document.getElementById("loadingOverlay");
            const resultCard = document.getElementById("resultCard");
            const imagesRow = document.getElementById("imagesRow");
            loadingOverlay.style.display = "block";
            resultCard.style.display = "none";
            imagesRow.style.display = "none";

            // Scroll to results
            resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });

            try {
                const response = await fetch("/predict", {
                    method: "POST",
                    body: formData,
                });

                const data = await response.json();

                loadingOverlay.style.display = "none";

                if (data.success) {
                    renderResults(data);
                } else {
                    alert("Error: " + (data.error || "Unknown error"));
                    resultsSection.style.display = "none";
                }
            } catch (err) {
                loadingOverlay.style.display = "none";
                alert("Network error: " + err.message);
                resultsSection.style.display = "none";
            }
        });
    }

    // ── Render results ──
    function renderResults(data) {
        const resultCard = document.getElementById("resultCard");
        const imagesRow = document.getElementById("imagesRow");

        // Badge
        const metricText = data.metrics ?
            `✓ Analysis Complete · Acc ${data.metrics.accuracy.toFixed(2)}% · P ${data.metrics.precision.toFixed(2)}% · R ${data.metrics.recall.toFixed(2)}% · F1 ${data.metrics.f1.toFixed(2)}%` :
            "✓ Analysis Complete";
        document.getElementById("resultBadge").textContent = metricText;

        // Top prediction
        const topPrediction = data.predictions.find(p => p.class === data.predicted_class) || data.predictions[0];
        document.getElementById("topPredIcon").textContent = topPrediction.icon;
        document.getElementById("topPredClass").textContent = data.predicted_class;
        document.getElementById("topConfValue").textContent = data.confidence.toFixed(1) + "%";

        // Animate confidence bar
        const topFill = document.getElementById("topConfFill");
        topFill.style.width = "0%"; // Reset for animation
        requestAnimationFrame(() => {
            requestAnimationFrame(() => {
                topFill.style.width = data.confidence + "%";
            });
        });

        // All predictions list
        const list = document.getElementById("predictionsList");
        list.innerHTML = "";
        data.predictions.forEach((pred, index) => {
            const item = document.createElement("div");
            item.className = "pred-item";
            item.style.animationDelay = `${index * 0.08}s`;
            item.innerHTML = `
                <span class="pred-icon ${pred.color_class}">${pred.icon}</span>
                <span class="pred-name">${pred.class}</span>
                <div class="pred-bar">
                    <div class="pred-bar-fill ${pred.color_class}" data-width="${pred.confidence}"></div>
                </div>
                <span class="pred-conf">${pred.confidence.toFixed(1)}%</span>
            `;
            list.appendChild(item);
        });

        // Animate prediction bars after a short delay
        setTimeout(() => {
            document.querySelectorAll(".pred-bar-fill").forEach(fill => {
                fill.style.width = fill.dataset.width + "%";
            });
        }, 200);

        // Images
        document.getElementById("resultOriginal").src = "data:image/png;base64," + data.original_image;

        const gradcamCard = document.getElementById("gradcamCard");
        if (data.gradcam_image) {
            document.getElementById("resultGradcam").src = "data:image/png;base64," + data.gradcam_image;
            gradcamCard.style.display = "block";
        } else {
            gradcamCard.style.display = "none";
        }

        resultCard.style.display = "block";
        imagesRow.style.display = "grid";
    }
});
