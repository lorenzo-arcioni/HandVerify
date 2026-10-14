"""
Rilevamento automatico delle zone di testo manoscritto (solo detection).

Sostituisce il disegno a mano delle ROI: dato un frame BGR restituisce i
rettangoli dei blocchi di testo. Non tocca preprocessing, modello o verifica:
il chiamante usa i rettangoli esattamente come farebbe con quelli disegnati.

Approccio classico, solo OpenCV/numpy (nessun modello da scaricare):
  1) grigio + correzione dell'illuminazione (divisione per lo sfondo sfocato)
  2) binarizzazione -> inchiostro = bianco
  3) chiusura morfologica orizzontale/verticale: parole -> righe -> blocco
  4) componenti connesse, filtro per area / densita' / forma
  5) si tengono i blocchi piu' grandi e si ordinano in modo stabile

Tutte le variabili da regolare sono qui sotto.
"""

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# PARAMETRI REGOLABILI
# ---------------------------------------------------------------------------

# Larghezza (px) a cui viene ridotto il frame prima della detection. Tutte le
# misure in pixel qui sotto si riferiscono a questa scala. Piu' basso = piu'
# veloce ma meno preciso sui tratti sottili.
WORK_WIDTH = 640

# --- 1) cosa conta come inchiostro ------------------------------------------
# Lato (px, DISPARI) della finestra con cui si stima lo sfondo (carta+ombre).
# Deve essere piu' grande dello spessore del tratto. Troppo piccolo: il tratto
# spesso viene scambiato per sfondo e sparisce. Troppo grande: le ombre non
# vengono compensate.
BG_BLUR = 31

# Soglia dell'inchiostro, 0-255. Dopo la normalizzazione la carta vale ~255;
# un pixel sotto questa soglia e' inchiostro.
#   piu' ALTA (es. 215-230): prende anche tratti chiari/sottili/biro azzurra,
#                            ma anche piu' ombre e texture della carta
#   piu' BASSA (es. 170-190): solo il nero deciso, ignora ombre e rumore
INK_THRESHOLD = 200

# --- 2) come si uniscono lettere e righe in blocchi -------------------------
# Frazioni della larghezza/altezza del frame ridotto. Sono la "colla".
# KX_FRAC unisce lettere -> parole -> righe (orizzontale).
#   troppo basso: le parole restano separate, ROI spezzettate
#   troppo alto:  i due campioni (sinistra/destra) si fondono in uno
KX_FRAC = 0.08
# KY_FRAC unisce righe -> blocco (verticale). Deve essere piu' grande
# dell'interlinea.
#   troppo basso: una ROI per ogni riga
#   troppo alto:  blocchi sopra/sotto si fondono, o si prende il foglio intero
KY_FRAC = 0.1
# Minimi in pixel, validi se le frazioni danno valori troppo piccoli.
KX_MIN = 9
KY_MIN = 5

# Rimuove i pixel isolati (rumore) prima di unire: lato (px) della finestra.
# 1 = disattivato. Alzalo se la carta e' "sporca" di puntini.
DENOISE_OPEN = 2

# --- 3) quali blocchi scartare ----------------------------------------------
# Area minima di un blocco come frazione del frame. Sotto: scartato.
#   alzalo se prende scarabocchi/macchie piccole
#   abbassalo se i tuoi campioni sono piccoli (poche parole)
MIN_AREA_FRAC = 0.004
# Area massima: sopra questa frazione il blocco e' considerato "tutto il
# frame" (bordo del foglio, ombra, scrivania) e scartato.
MAX_AREA_FRAC = 0.85
# Rapporto larghezza/altezza ammesso: [1/MAX_ASPECT, MAX_ASPECT]. Scarta
# forme troppo allungate (bordi del foglio, righe stampate).
MAX_ASPECT = 12
# Densita' di inchiostro ammessa nel blocco (frazione di pixel di inchiostro).
#   sotto il minimo: blocco troppo vuoto (ombra, riflesso)
#   sopra il massimo: blocco troppo pieno (macchia, zona scura)
MIN_INK = 0.01
MAX_INK = 0.5

# --- 4) risultato -----------------------------------------------------------
# Quanti blocchi tenere (i piu' grandi per area). Per A e B: 2.
MAX_REGIONS = 2
# Margine aggiunto attorno a ogni blocco, come frazione del suo lato.
MARGIN = 0.04


def _odd(n):
    """OpenCV vuole dimensioni dispari per medianBlur."""
    n = int(n)
    return n if n % 2 == 1 else n + 1


def _ink_mask(gray):
    """Maschera binaria dell'inchiostro (255 = inchiostro), robusta a ombre."""
    bg = cv2.medianBlur(gray, max(3, _odd(BG_BLUR)))
    norm = cv2.divide(gray, bg, scale=255)  # sfondo -> ~255, indipendente dalla luce
    norm = cv2.GaussianBlur(norm, (3, 3), 0)
    _, mask = cv2.threshold(norm, INK_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
    return mask


def detect_text_regions(frame_bgr, max_regions=MAX_REGIONS, margin=MARGIN,
                        min_area_frac=MIN_AREA_FRAC):
    """Ritorna una lista di (x, y, w, h) in coordinate del frame originale.

    L'ordine e' stabile: da sinistra a destra (o dall'alto in basso se i due
    blocchi sono impilati), cosi' A e B non si scambiano fra un frame e l'altro.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return []

    H, W = frame_bgr.shape[:2]
    scale = WORK_WIDTH / W if W > WORK_WIDTH else 1.0
    small = cv2.resize(frame_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \
        if scale != 1.0 else frame_bgr
    h, w = small.shape[:2]

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mask = _ink_mask(gray)

    if DENOISE_OPEN > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((DENOISE_OPEN, DENOISE_OPEN), np.uint8))

    kx = max(KX_MIN, int(w * KX_FRAC))
    ky = max(KY_MIN, int(h * KY_FRAC))
    merged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 3)))
    merged = cv2.morphologyEx(merged, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, ky)))

    n, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)

    candidates = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        box_area = bw * bh
        if box_area < min_area_frac * w * h:
            continue
        if box_area > MAX_AREA_FRAC * w * h:
            continue
        aspect = bw / max(bh, 1)
        if aspect > MAX_ASPECT or aspect < 1 / MAX_ASPECT:
            continue
        ink = cv2.countNonZero(mask[y:y + bh, x:x + bw]) / box_area
        if not (MIN_INK < ink < MAX_INK):
            continue
        candidates.append((box_area, x, y, bw, bh))

    candidates.sort(reverse=True)
    boxes = [c[1:] for c in candidates[:max_regions]]

    # ordine stabile
    if len(boxes) == 2:
        (x1, y1, w1, h1), (x2, y2, w2, h2) = boxes
        stacked = abs((y1 + h1 / 2) - (y2 + h2 / 2)) > abs((x1 + w1 / 2) - (x2 + w2 / 2))
        boxes.sort(key=(lambda b: b[1]) if stacked else (lambda b: b[0]))
    else:
        boxes.sort(key=lambda b: b[0])

    out = []
    for x, y, bw, bh in boxes:
        mx, my = int(bw * margin) + 2, int(bh * margin) + 2
        x0, y0 = max(0, x - mx), max(0, y - my)
        x1, y1 = min(w, x + bw + mx), min(h, y + bh + my)
        out.append((int(x0 / scale), int(y0 / scale),
                    int((x1 - x0) / scale), int((y1 - y0) / scale)))
    return out
