# Materials and Methods

## 1. Study Design

This retrospective methodological study evaluates a deep learning pipeline for the automated detection and classification of gastrointestinal diseases from endoscopic images. The experimental unit was an individual endoscopic image, and the primary objective was to estimate out-of-sample discrimination across nine diagnostic categories. The analysis was conducted using a fixed random seed of 42 and a prespecified central configuration file (`configs/config.yaml`). Model development, checkpoint selection, and final evaluation were separated into training, validation, and test partitions to mitigate information leakage. The pipeline comprised the following stages: (i) manifest construction and duplicate-conflict removal, (ii) stratified data partitioning, (iii) pretrained feature extraction using an EfficientNetV2-S backbone, (iv) feature-space augmentation via the Synthetic Minority Over-sampling Technique (SMOTE) applied exclusively to the training partition, (v) training of a lightweight classification head, and (vi) evaluation using standard classification metrics and Gradient-weighted Class Activation Mapping (Grad-CAM) visualizations.

## 2. Ethical Approval

The dataset was supplied as an existing image collection for algorithm-development research. The project repository does not contain an ethics-committee identifier, a consent statement, or a documented de-identification protocol. Consequently, the following information must be completed by the study team before submission: institutional review board name and approval number, waiver or acquisition of informed consent, data-deidentification procedure, and compliance with applicable national regulations. No patient-identifying information is used by the training or evaluation scripts.

## 3. Dataset Acquisition

Images were acquired from the project dataset stored in class-specific directories under `DATA/`. The verified inventory contained 8,567 image files across nine class directories. Images were read as RGB files using the Python Imaging Library (Pillow). The dataset source institution, acquisition dates, endoscope manufacturers, patient-level identifiers, and whether multiple frames originated from the same examination were not recorded in the available repository and should be reported separately. The supported image formats included JPEG, PNG, BMP, TIFF, and related extensions.

## 4. Disease Categories

The active configuration defines nine diagnostic categories: Antral Gastritis, Colitis, Erosive Antral Gastritis, Esophagitis, Hiatus Hernia, Normal, Pangastritis, Portal Gastropathy (PGP), and Ulcer. The raw class counts were as follows: Antral Gastritis ($n=1{,}642$), Colitis ($n=163$), Erosive Antral Gastritis ($n=1{,}383$), Esophagitis ($n=364$), Hiatus Hernia ($n=1{,}244$), Normal ($n=680$), Pangastritis ($n=1{,}219$), PGP ($n=842$), and Ulcer ($n=1{,}030$). After the application of a SHA-1-based duplicate-conflict removal procedure, which eliminated byte-identical files with contradictory labels and collapsed same-label copies, the deduplicated inventory contained 6,905 images with the following per-class counts: Antral Gastritis ($n=1{,}099$), Colitis ($n=163$), Erosive Antral Gastritis ($n=1{,}382$), Esophagitis ($n=238$), Hiatus Hernia ($n=647$), Normal ($n=680$), Pangastritis ($n=1{,}201$), PGP ($n=800$), and Ulcer ($n=695$). The class imbalance ratio between the most frequent class (Pangastritis, $n=1{,}201$) and the least frequent class (Colitis, $n=163$) was approximately 7.4:1.

## 5. Annotation/Reference Standard

The directory label assigned to each image was used as the reference label during model development and testing. The available codebase does not document the annotator qualifications, the number of independent readers, the adjudication procedure, the diagnostic criteria, or histopathological confirmation. These details should be added from the original data-collection protocol. Accordingly, the reported results measure agreement with the supplied dataset labels and should not be described as agreement with an independently verified clinical reference standard.

## 6. Data Splitting

The deduplicated manifest was divided using stratified sampling with a fixed random seed of 42. The target proportions were 70\% for training, 15\% for validation, and 15\% for testing, yielding 4,833, 1,036, and 1,036 images, respectively. Stratification was performed at the image-label level using a two-stage `train_test_split` procedure from scikit-learn: the full manifest was first partitioned into a training set and a remainder, after which the remainder was partitioned into validation and test sets with the relative test proportion computed as $0.15 / (0.15 + 0.15) = 0.5$. This ensured that each class was represented in all three partitions in proportion to its frequency in the deduplicated dataset. It is important to note that the evaluation and Grad-CAM scripts use a separate data-loading pathway (`src/data/preprocessing.py`) that does not apply the duplicate-conflict removal step; consequently, the splits used by those scripts are derived from the full 8,567-image inventory rather than the deduplicated 6,905-image manifest. If multiple frames originated from a single patient or examination, patient-level grouping should be applied in a future reanalysis to prevent information leakage.

## 7. Preprocessing

Two preprocessing pathways were implemented in the project. The first pathway, used by the primary training pipeline, resized all images to $96 \times 96$ pixels and converted them to tensors. Pixel values were normalized using ImageNet channel statistics, with mean $[0.485, 0.456, 0.406]$ and standard deviation $[0.229, 0.224, 0.225]$. The normalized images were then passed through a pretrained EfficientNetV2-S backbone (with the classifier head replaced by an identity mapping) to extract 1,280-dimensional feature embeddings. The backbone was frozen (all parameters set to `requires_grad = False`) and operated in evaluation mode. The extracted embeddings were subsequently standardized using a `StandardScaler` fitted exclusively on the training partition, so that each feature had zero mean and unit variance in the training set. The same scaler transformation was applied to the validation and test embeddings.

The second pathway, used by the evaluation and Grad-CAM scripts, resized images directly to $224 \times 224$ pixels, converted them to tensors, and applied the same ImageNet normalization. This pathway did not apply center cropping or a separate 256-pixel resize step.

## 8. Augmentation

Data augmentation was applied only to the training partition. In the primary training pipeline, the training transform comprised random horizontal flipping, random rotation by up to 10 degrees, and color jitter with brightness and contrast perturbations of 0.2, applied before tensor conversion and normalization. The secondary data-loading pathway, used by the evaluation and Grad-CAM scripts, applied random horizontal flipping and random rotation by up to 10 degrees to training images. Validation and test images were not augmented in either pathway. The central configuration file additionally specifies vertical flipping, random rotation of up to 20 degrees, color jitter with brightness, contrast, and saturation perturbations of 0.3 and hue perturbation of 0.1, and random resized cropping with scale range $[0.8, 1.0]$; however, these settings are not applied by the active data-loading implementation and were therefore excluded from the present methodological description.

In addition to geometric and photometric augmentation, feature-space augmentation was performed using the Synthetic Minority Over-sampling Technique (SMOTE) with $k=5$ nearest neighbors. SMOTE was applied exclusively to the standardized training embeddings to balance the class distribution by synthesizing new minority-class samples along the line segments connecting a minority-class sample to one of its $k$ nearest neighbors. For a minority-class sample $\mathbf{x}_i$ and a randomly selected neighbor $\mathbf{x}_j$, a synthetic sample was generated as

\begin{equation}
    \mathbf{x}_{\text{new}} = \mathbf{x}_i + \lambda (\mathbf{x}_j - \mathbf{x}_i), \quad \lambda \sim U(0, 1).
\end{equation}

The number of synthetic samples generated per minority class was set to the difference between the majority-class count and the minority-class count, thereby equalizing all classes to the majority-class size. Validation and test embeddings were never resampled.

## 9. Class Imbalance

Class imbalance was addressed through three complementary mechanisms. First, inverse-frequency class weights were computed on the training partition as

\begin{equation}
    w_c = \frac{N_{\text{total}}}{C \cdot N_c},
\end{equation}

where $N_{\text{total}}$ is the total number of training samples, $C$ is the number of classes, and $N_c$ is the number of training samples in class $c$. These weights were then normalized as

\begin{equation}
    \hat{w}_c = \sqrt{\frac{w_c}{\bar{w}}},
\end{equation}

where $\bar{w}$ is the mean of the raw weights. Second, a `WeightedRandomSampler` was used to sample training batches with replacement, with sampling probabilities proportional to the normalized class weights, so that minority classes contributed more frequently to each epoch. Third, the normalized class weights were incorporated directly into the cross-entropy loss function. Performance was summarized using macro-averaged precision, recall, and F1-score in addition to overall accuracy, reducing reliance on the majority classes. Class weights and sampling were computed using training data only.

## 10. EfficientNet Architecture

The feature-extraction backbone was EfficientNetV2-S, initialized with ImageNet-pretrained weights from `torchvision`. The original classifier head was replaced with an identity mapping, and the backbone was frozen to serve as a fixed feature extractor. The backbone produced 1,280-dimensional embeddings per image. A lightweight classification head was then trained on the standardized embeddings. The head architecture was a two-layer multilayer perceptron (MLP) of the form

\begin{equation}
    \mathbf{h} = \text{Dropout}_{0.35}\left(\text{ReLU}\left(\mathbf{W}_1 \mathbf{x} + \mathbf{b}_1\right)\right),
\end{equation}

\begin{equation}
    \hat{\mathbf{y}} = \mathbf{W}_2 \mathbf{h} + \mathbf{b}_2,
\end{equation}

where $\mathbf{W}_1 \in \mathbb{R}^{256 \times 1280}$, $\mathbf{b}_1 \in \mathbb{R}^{256}$, $\mathbf{W}_2 \in \mathbb{R}^{9 \times 256}$, and $\mathbf{b}_2 \in \mathbb{R}^{9}$. The same head architecture was used for all six model configurations evaluated in the comparison (CNN, MLP, MobileNet, EfficientNet, ViT, and ensemble). Critically, the active training pipeline (`src/pipelines/training_pipeline.py`) does not instantiate distinct backbone architectures for each named configuration; instead, all six configurations are trained on the same EfficientNetV2-S embeddings using the identical MLP head architecture, with only the random seed differing between configurations. The model names in the configuration file therefore serve as experimental labels rather than distinct architectural implementations. The ensemble configuration, defined in `src/models/ensemble.py`, combines the logits of MobileNet, EfficientNet, and ViT using fixed weights of 0.2, 0.4, and 0.4, respectively; however, this ensemble is not invoked by the active training pipeline.

## 11. Training

The classification head was trained for 8 epochs using the AdamW optimizer with a learning rate of $10^{-3}$ and weight decay of 0.01. For each model configuration, the classification head was trained twice: once to generate validation predictions and once to generate test predictions. Both training runs used the same SMOTE-balanced training embeddings but were initialized with different random seeds, computed as $\text{seed} + \text{model\_index}$ for the $i$-th model configuration. The validation predictions were not used for model selection or early stopping; they were computed but discarded. The trained classification head was not persisted; only the test predictions were retained for evaluation. Consequently, the checkpoint file `checkpoints/best_model.pth` referenced by the evaluation and Grad-CAM scripts is not produced by the active training pipeline, and its provenance must be verified. The loss function was cross-entropy with class weights and label smoothing of 0.05:

\begin{equation}
    \mathcal{L} = -\sum_{c=1}^{C} \hat{w}_c \, y_c \log(p_c),
\end{equation}

where $y_c$ is the smoothed one-hot label and $p_c$ is the softmax probability for class $c$. Label smoothing replaced the hard one-hot targets with

\begin{equation}
    y_c^{\text{smooth}} = (1 - \alpha) \, y_c + \frac{\alpha}{C},
\end{equation}

with $\alpha = 0.05$. Training batches were drawn using the `WeightedRandomSampler` with a batch size of $\min(512, N_{\text{train}})$. The model was trained in full-batch mode when the training set was smaller than 512 samples. The central configuration file specifies additional training settings, including a learning rate of $10^{-4}$, a cosine learning-rate schedule, automatic mixed precision, gradient clipping at 1.0, label smoothing of 0.1, early stopping with patience of 15 epochs monitoring validation macro-F1, and checkpointing of the best model; however, these settings are not implemented in the active training pipeline and were therefore excluded from the present methodological description. All experiments used the same random seed, class definitions, and data partitions.

## 12. Explainability

Gradient-weighted Class Activation Mapping (Grad-CAM) was used to generate class-specific heatmaps for selected test images. A functional Grad-CAM implementation is available in the web application module (`webapp/app.py`), which uses the `pytorch_grad_cam` library. The standalone Grad-CAM generation script (`run_gradcam.py`) imports a `generate_gradcam` function from `src.evaluation.explainability`; however, this module is not present in the current codebase, and the standalone script would fail at import time. The web application implementation auto-detects the target layer as the last convolutional layer of the network. For a target class $c$, the gradients of the class logit $y^c$ with respect to the activation maps $A^k$ of the final convolutional layer were spatially averaged to obtain channel importance weights:

\begin{equation}
    \alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A_{i,j}^k},
\end{equation}

where $Z$ is the number of spatial locations in the activation map. The heatmap was computed as a weighted combination of the forward activation maps followed by a ReLU activation:

\begin{equation}
    L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right).
\end{equation}

The resulting heatmap was resized to the input resolution and overlaid on the original endoscopic image. The `run_gradcam.py` script specifies generation of two overlays per class from the test partition, saved to `results/gradcam/`; however, because the referenced `generate_gradcam` module is absent, the overlays present in the `results/gradcam/` directory were not produced by the current codebase and their provenance must be verified. The web application implementation generates a Grad-CAM overlay for the predicted class of each uploaded image and returns it as a base64-encoded PNG. The overlays were used for qualitative assessment of whether model attention corresponded to visible mucosal abnormalities; no formal localization score was calculated.

## 13. Evaluation Metrics

For each class, precision, recall, and F1-score were calculated from the predicted and reference labels using the `precision_recall_fscore_support` function from scikit-learn with macro averaging and `zero_division=0`. Overall accuracy was defined as the proportion of correctly classified test images:

\begin{equation}
    \text{Accuracy} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}[\hat{y}_i = y_i],
\end{equation}

where $N$ is the number of test samples, $\hat{y}_i$ is the predicted label, and $y_i$ is the reference label. Per-class precision, recall, and F1-score were defined as

\begin{equation}
    \text{Precision}_c = \frac{TP_c}{TP_c + FP_c}, \qquad
    \text{Recall}_c = \frac{TP_c}{TP_c + FN_c}, \qquad
    F1_c = \frac{2 \cdot \text{Precision}_c \cdot \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c},
\end{equation}

where $TP_c$, $FP_c$, and $FN_c$ denote true positives, false positives, and false negatives for class $c$, respectively. Macro-averaged metrics were computed as the unweighted mean of the per-class values, giving each class equal weight regardless of its support. A confusion matrix was generated for each model configuration and saved as a heatmap. The central configuration additionally specifies ROC curve and AUC computation; however, the `plot_roc_curves` function in the active evaluation module is a stub that returns an empty dictionary, and the available ROC artifact was generated from a different label configuration and was treated as auxiliary rather than definitive evidence for the current nine-class experiment. The standalone evaluation script (`evaluate_test.py`) references a `f1_macro` key that is not returned by the evaluation function, which would raise a `KeyError` at runtime. Calibration metrics, including expected calibration error and Brier score, were not implemented.

## 14. Statistical Analysis

Results were summarized descriptively using counts, percentages, per-class precision, recall, F1-score, accuracy, and confusion matrices. No hypothesis tests, confidence intervals, bootstrap intervals, repeated-seed estimates, or comparisons adjusted for multiple testing were implemented in the current analysis. Consequently, differences between model configurations are exploratory and should not be interpreted as statistically significant. A confirmatory analysis should repeat training across independent random seeds, report 95\% bootstrap confidence intervals on the held-out test set, and use paired tests such as bootstrap comparison or McNemar's test for accuracy differences on identical test images. Calibration should be assessed on the validation partition and reported separately from final test discrimination.