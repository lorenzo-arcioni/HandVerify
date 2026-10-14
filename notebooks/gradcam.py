# %%
import sys
sys.path.append('/home/lorenzo/Documenti/GitHub/HandVerify')

from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image

from src.models import get_model
from src.data.transforms import get_test_transforms
from src.interpretability import compute_pairwise_gradcam, overlay_cam_on_image
from src.utils import get_device

device = get_device()

# %% CONFIG
BACKBONE = "resnet18"
LOSS_TYPE = "contrastive"      # bce | contrastive | triplet
EMBEDDING_DIM = 32
LEVEL = "final"                # "final" (layer4) | "stride16" (layer3)
RESULTS = "results"            # "results" oppure "results2"

IMG_A = "/percorso/immagine_a.png"
IMG_B = "/percorso/immagine_b.png"
LABEL = "genuine"              # "genuine" | "impostor"

SIZE = 448
EXP = f"{BACKBONE}_{LOSS_TYPE}_iam_to_iam"
D = Path("/home/lorenzo/Documenti/GitHub/HandVerify") / RESULTS / LOSS_TYPE / f"{LOSS_TYPE}_experiments" / EXP

# %% Modello e soglia
model = get_model(BACKBONE, model_type=LOSS_TYPE, in_channels=1, freeze_backbone_layers=0,
                  dropout=0.2, embedding_dim=EMBEDDING_DIM)
model.load_state_dict(torch.load(D / f"{EXP}_best.pth", map_location=device))
model = model.to(device).eval()
thr = float(pd.read_csv(D / f"{EXP}_final_metrics.csv")["eer_threshold"].values[0])

body = model.encoder[0]
if BACKBONE.startswith("resnet"):
    layer = list(body.children())[3 if LEVEL == "stride16" else 4]
else:
    s16 = {"efficientnet_b0": 5, "efficientnet_b1": 5, "mobilenet_v3_small": 8, "mobilenet_v3_large": 12}[BACKBONE]
    layer = body[s16 if LEVEL == "stride16" else len(body) - 1]

# %% Grad-CAM
transform = get_test_transforms(SIZE)
load = lambda p: transform(Image.open(p).convert("L")).unsqueeze(0).to(device).requires_grad_(True)
gray = lambda p: np.array(Image.open(p).convert("L").resize((SIZE, SIZE)))

t1, t2 = load(IMG_A), load(IMG_B)
cam1, cam2, _ = compute_pairwise_gradcam(model, LOSS_TYPE, t1, t2, device, target_layer=layer)

with torch.no_grad():
    score = float(model(t1, t2).squeeze()) if LOSS_TYPE == "bce" else float(F.cosine_similarity(model(t1), model(t2)))
ok = (score >= thr) == (LABEL == "genuine")

fig, axes = plt.subplots(1, 2, figsize=(9, 5))
for ax, g, cam, p in zip(axes, (gray(IMG_A), gray(IMG_B)), (cam1, cam2), (IMG_A, IMG_B)):
    ax.imshow(cv2.cvtColor(overlay_cam_on_image(g, cam), cv2.COLOR_BGR2RGB))
    ax.set_title(Path(p).name, fontsize=8)
    ax.axis("off")
fig.suptitle(f"{RESULTS} | {BACKBONE} {LOSS_TYPE} | {LEVEL}\n"
             f"{LABEL} | score={score:.3f} (thr {thr:.3f}) {'OK' if ok else 'ERRORE'}", fontsize=10)
plt.tight_layout()
plt.show()