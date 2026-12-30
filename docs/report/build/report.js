// Builds docs/report/ChessSnap_Report.docx (needs: npm install docx). Numbers from docs/PROJECT_LOG.md.
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, HeadingLevel, LevelFormat, BorderStyle, Footer, PageNumber, ExternalHyperlink,
} = require("docx");

const path = require("path");
const FIG = path.join(__dirname, "..", "figures") + "/";
const OUT = path.join(__dirname, "..", "ChessSnap_Report.docx");
const FONT = "Arial";
const CONTENT = 9026;            // A4 width 11906 minus 1-inch margins (DXA)
const IMG_W = 600;               // px at 96 dpi, about 6.25 in

// ---------- helpers ----------
function runs(text, base = {}) {
  // **bold** spans inside a string
  return text.split(/(\*\*[^*]+\*\*)/).filter(Boolean).map((s) =>
    s.startsWith("**") ? new TextRun({ ...base, text: s.slice(2, -2), bold: true }) : new TextRun({ ...base, text: s }));
}
const P = (text, opts = {}) => new Paragraph({ children: runs(text), spacing: { after: 120, line: 276 },
  alignment: AlignmentType.JUSTIFIED, ...opts });
const H1 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(text)] });
const H2 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(text)] });
const BUL = (text) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, children: runs(text),
  spacing: { after: 60, line: 264 } });
const NUM = (text) => new Paragraph({ numbering: { reference: "objectives", level: 0 }, children: runs(text),
  spacing: { after: 60, line: 264 } });
const CAPTION = (text) => new Paragraph({ children: runs(text, { italics: true, size: 18, color: "555555" }),
  spacing: { before: 60, after: 200 }, alignment: AlignmentType.LEFT });

function figure(file, w, h, caption) {
  const height = Math.round(IMG_W * h / w);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 0 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: fs.readFileSync(FIG + file),
        transformation: { width: IMG_W, height }, altText: { title: caption, description: caption, name: file } })] }),
    CAPTION(caption),
  ];
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(widths, header, rows, caption) {
  const cell = (text, w, head, bold) => new TableCell({
    borders, width: { size: w, type: WidthType.DXA },
    shading: head ? { fill: "E9F1FB", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ children: runs(text, { size: 19, bold: head || bold }), spacing: { after: 0 } })],
  });
  const total = widths.reduce((a, b) => a + b, 0);
  return [
    new Table({
      width: { size: total, type: WidthType.DXA }, columnWidths: widths,
      rows: [
        new TableRow({ tableHeader: true, children: header.map((t, i) => cell(t, widths[i], true)) }),
        ...rows.map((r) => new TableRow({ cantSplit: true, children: r.map((t, i) => cell(t, widths[i], false)) })),
      ],
    }),
    CAPTION(caption),
  ];
}

// ---------- content ----------
const children = [
  // title block
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 600, after: 120 },
    children: [new TextRun({ text: "ChessSnap: From a Chessboard Photo to the Best Move", bold: true, size: 36 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 },
    children: [new TextRun({ text: "Computer Vision Course Project: Final Report", size: 24, color: "444444" })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 },
    children: [new TextRun({ text: "Hashim Sultan  ·  Roll No. BSAI-23058  ·  December 2026", size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 360 },
    children: [new TextRun({ text: "Code and results: ", size: 20, color: "444444" }),
      new ExternalHyperlink({ link: "https://github.com/hash-sultan/ChessSnap",
        children: [new TextRun({ text: "github.com/hash-sultan/ChessSnap", size: 20, style: "Hyperlink" })] })] }),

  H1("Abstract"),
  P("ChessSnap reads a chess position from one smartphone photo and returns the best move. A YOLO11n-pose model finds " +
    "the board's four corners, a YOLO26n detector finds and labels every piece in the photo, each piece is placed on its " +
    "square through the board's homography, and the system picks the most likely position that obeys the rules of chess " +
    "before asking the Stockfish engine for the best move. On the ChessReD test split (306 photos) the fully automatic " +
    "system gets **93.8% of boards exactly right**, against 15.26% for the published end-to-end baseline, although the two " +
    "systems make different input assumptions (Section 6). On a chess set that no model was trained on, it gets 3.66 " +
    "squares wrong per photo and 35% of photos fully right, so a user with an unfamiliar set usually corrects a square or " +
    "two, which the app supports. Most remaining errors come from low camera angles, shadows and pawns hidden behind " +
    "other pieces."),

  H1("1  Introduction"),
  P("A player who wants to analyse a position from an over-the-board game must first enter every piece into a computer " +
    "by hand, which is slow and error-prone. Reading the position from a photo removes that step, but the task is harder " +
    "than it looks: pieces look alike from low angles, they hide each other, and chess sets differ in shape, colour and " +
    "lighting. The proposal set four objectives:"),
  NUM("Build a web app that accepts a chessboard photo and shows the recognised position, its FEN string and the best move."),
  NUM("Implement a modular recognition pipeline with pretrained models: board corners, square occupancy and piece classification."),
  NUM("Evaluate it on ChessReD and compare it with the published end-to-end baseline."),
  NUM("Analyse the errors by camera angle, lighting and piece type."),
  P("All four were met, as were both stretch goals (automatic corners and a YOLO piece detector). The final system " +
    "departs from the proposed design in several places where measurements showed a better option; Section 6.1 lists " +
    "each departure and its reason.", { spacing: { before: 120, after: 120, line: 276 }, alignment: AlignmentType.JUSTIFIED }),

  H1("2  Related work"),
  P("Chess recognition systems are either modular or end-to-end. Wölflein and Arandjelović [2] find the board corners, " +
    "warp the board to a top-down view and classify each square with one CNN for occupancy and one for piece type; " +
    "trained on synthetic renders, they report 0.23% of squares wrong and adapt to a new chess set from two photos of " +
    "the starting position. Czyzewski et al. [3] focus on finding the board robustly with classical computer vision. " +
    "Masouris and van Gemert [1] introduced ChessReD, a dataset of real smartphone photos, and an end-to-end CNN that " +
    "predicts all 64 squares from the whole image; it gets 15.26% of test boards fully right, the baseline used here. " +
    "ChessSnap follows the modular approach but replaces the per-square classifiers with an object detector " +
    "(YOLO [5, 6]) trained on several real chess sets."),

  H1("3  Data"),
  ...table([2200, 3726, 3100], ["Dataset", "Contents", "Use"], [
    ["ChessReD2K [1]", "2,078 real phone photos of one chess set from 3 phones, with board corners, positions and piece boxes (the ChessReD subset with corner labels). CC BY-NC-SA 4.0", "Training and the main test set, with the official split (test: 306 photos)"],
    ["Fenit [7]", "491 photos of a different board and set, with piece boxes. CC BY 4.0", "Training of both YOLO models; test: 47 photos"],
    ["Three Roboflow Universe sets [8]", "8,169 photos of other chess sets with piece boxes (block, fhv, getchess). CC BY 4.0", "Training of the piece detector"],
    ["Roboflow chessvision [8]", "114 photos (1,915 pieces) of yet another set. CC BY 4.0", "Never trained on: the test for unseen chess sets"],
  ], "Table 1. Datasets. Roboflow exports contain augmented copies of each photo; these were removed so that no photo " +
     "appears on both sides of a split. The piece detector trained on 9,188 photos and validated on 1,196."),

  H1("4  Method"),
  ...figure("fig1_pipeline.png", 1667, 348, "Figure 1. The ChessSnap pipeline."),
  P("**Board corners.** A YOLO11n-pose model treats each board corner as an object with one keypoint. It was trained " +
    "on ChessReD and Fenit (80 epochs, 53 minutes on a Colab T4 GPU). When it is not sure of all four corners, a " +
    "classical detector (Canny edges, Hough lines and a RANSAC fit of the 8×8 lattice) runs instead. The app draws the " +
    "grid on the photo; the user confirms it with one tap or moves a corner."),
  P("**Board turn.** The corners do not say which one is a8. The system uses the colour of the corner squares (a8 and " +
    "h1 are light) and where the white and black pieces stand; a button turns the board if this is wrong."),
  P("**Pieces.** A YOLO26n detector, fine-tuned from COCO-pretrained weights for 60 epochs, finds every piece in the " +
    "whole photo and gives it one of 12 classes (6 types × 2 colours). Each box is placed on the square under a point " +
    "just above its bottom edge, projected through the homography, because a tall piece leans over the square behind " +
    "it. The detector runs on the whole photo rather than the warped board, since warping stretches tall pieces and " +
    "public datasets label pieces on whole photos. Both models are exported to ONNX and run with onnxruntime, so the " +
    "app needs no training library; pieces take 0.08 s per photo on a desktop CPU."),
  P("**Legal decoding.** Instead of only rejecting impossible positions, the system chooses the most likely position " +
    "that obeys the rules: one king per side, kings not adjacent, no pawns on the first or last rank, at most 8 pawns " +
    "and 16 pieces per side, and not both kings in check. A confident detection counts as certainly a piece, so the " +
    "rules change its type rather than delete it."),
  P("**Engine and app.** The position becomes a FEN string (castling rights are read from the board) and Stockfish [9] " +
    "returns the best move, drawn on the board. The Gradio app works in a phone browser. It suggests retaking the " +
    "photo when the camera angle is very low, and lets the user correct any square, which recomputes the move."),
  ...figure("fig2_example.png", 1738, 819, "Figure 2. A ChessReD test photo: (a) corners found by the model, the grid and " +
    "the detected pieces; (b) the board warped to a top-down view through the homography."),

  H1("5  Results"),
  P("**Metrics.** Boards exactly right (no wrong square, the baseline's metric), boards with at most one mistake, and " +
    "wrong squares per photo. \"Fully automatic\" means the corners and the board turn come from the app itself, and a " +
    "wrong turn counts as a wrong board."),
  H2("5.1  ChessReD"),
  P("Figure 3 shows how the fully automatic result on the ChessReD test split grew as the system changed. The final " +
    "system gets 93.8% of boards exactly right and 97.1% with at most one mistake; 0.43% of squares are wrong and the " +
    "board turn is wrong on 1.0% of photos. The corner model places all four corners within half a square on 100% of " +
    "the test photos, against 97% for the classical detector (95% against 82% on Fenit's test photos)."),
  ...figure("fig3_progression.png", 1574, 658, "Figure 3. Boards exactly right on the ChessReD test split, fully automatic, " +
    "as the system developed. Upright crops turn each board so the camera side is at the bottom before cropping squares."),
  H2("5.2  A chess set no model has seen"),
  P("ChessReD shows one chess set, so it is a best case. On the chessvision set, which no model was trained on, the " +
    "original ResNet-18 [4] classifiers got 9.13 squares wrong per photo, mostly wrong piece types (6.1 per photo): they had " +
    "learned the shapes of one set. The detector, trained on five different sets, more than halves the errors " +
    "(Figure 4)."),
  ...figure("fig4_unseen.png", 1565, 578, "Figure 4. Wrong squares per photo on the never-seen chessvision set (106 photos " +
    "scored). The occupancy fix stops the rules from deleting confidently detected pieces."),
  H2("5.3  YOLO26n against YOLO11n"),
  P("The proposal named YOLO26. The piece detector was first trained as YOLO11n, whose export format was known to " +
    "work, and then retrained as YOLO26n with the same data and settings (Table 2). YOLO26n is as good or better on " +
    "every measure and clearly better on the unseen set, so the app uses it."),
  ...table([4426, 2300, 2300], ["Measure", "YOLO11n", "YOLO26n"], [
    ["Unseen set: wrong squares per photo", "4.18", "**3.66**"],
    ["Unseen set: photos fully right", "24%", "**35%**"],
    ["Unseen set: detection mAP50", "0.736", "**0.758**"],
    ["Fenit test: wrong squares per photo", "0.40", "0.37"],
    ["ChessReD test, fully automatic: boards exactly right", "93.1%", "**93.8%**"],
    ["Parameters", "2.59 M", "2.39 M"],
  ], "Table 2. The two piece detectors, trained once each with identical data and settings."),
  H2("5.4  Error analysis"),
  P("Each of the 306 ChessReD test photos was measured for camera elevation (from the corners), brightness, " +
    "overexposure and uneven light (the spread of brightness across the empty light squares), and the photos were split " +
    "into thirds. Low camera angles and shadows measurably cost boards (Figure 5; Fisher exact test p = 0.03 for both, " +
    "suggestive rather than conclusive given about six comparisons). Brightness, overexposure and the phone model " +
    "showed no reliable effect. By piece type, most of the 88 wrong squares are **missed pieces**, above all pawns " +
    "(25), which are small and often hidden behind bigger pieces; confusions between piece types are rare (97.3–99.3% " +
    "of each piece type read correctly). This analysis was run with the YOLO11n detector, before the switch to YOLO26n."),
  ...figure("fig5_errors.png", 1594, 637, "Figure 5. Boards exactly right by camera elevation and by uneven light, in " +
    "thirds of the ChessReD test photos."),

  H1("6  Discussion"),
  H2("6.1  Departures from the proposal"),
  ...table([2500, 2900, 3626], ["Proposal", "Built", "Why"], [
    ["User taps the 4 corners", "Corners found automatically; the user confirms or moves one", "Tapping was slow on a phone; the learned corner model proved reliable (a stretch goal)"],
    ["ResNet-18 occupancy and piece CNNs on warped squares", "YOLO26n detector on the whole photo; the CNNs remain as a fallback", "The CNNs learned one set's shapes and failed on others (9.13 wrong squares per photo on the unseen set)"],
    ["Backbone ablation: ResNet-18, MobileNetV3, EfficientNet-B0", "Run on 30 test photos; ResNet-18 kept", "Differences were a few boards; later superseded by the detector"],
    ["FEN legality check", "Legal decoding: the most likely legal position", "Rejecting a board gives the user nothing; choosing the best legal board fixes many single-square errors"],
    ["Few-shot adaptation from a starting-position photo", "Built, measured, removed from the app", "It made the classifiers worse (unseen set 9.00 → 13.39, Fenit 6.29 → 6.91 wrong squares per photo)"],
    ["Synthetic training data (chesscog)", "Not used", "Real photos of other chess sets were available and closer to real use"],
    ["About 50 own photos of local sets", "The public chessvision set as the never-seen test", "No own photos were taken; a public set of an unseen chess set fills the same role"],
    ["YOLO26 for the corner model", "YOLO11n-pose", "It already finds every ChessReD test board; the piece detector does use YOLO26n"],
  ], "Table 3. Where the final system differs from the proposal, and why."),
  H2("6.2  Limitations"),
  BUL("**The baseline comparison is not like-for-like.** Both are measured on ChessReD test photos, but ChessSnap " +
      "finds the board first and was trained on the ChessReD2K subset, while the baseline predicts from the whole image."),
  BUL("**ChessReD is a best case.** Its test photos show the same set as its training photos. On an unseen set only " +
      "35% of photos are fully right, so correcting a square or two is the normal case for a new set."),
  BUL("**Some photos give no result.** 8 of the 114 unseen photos and 12 of the 47 Fenit test photos were left out of " +
      "the scores because no board was found or the pieces fell off the grid."),
  BUL("**Each model was trained once**, so the effect of training randomness on the YOLO26n gain is not measured."),
  BUL("**No own photos.** Evidence on new chess sets comes from public datasets rather than local sets."),

  H1("7  Conclusion"),
  P("ChessSnap meets the proposal's four objectives and both stretch goals. A learned corner model, a YOLO26n piece " +
    "detector placed on the board through the homography, and decoding under the rules of chess get 93.8% of ChessReD " +
    "test boards exactly right without any user input, and the piece detector halves the errors of per-square " +
    "classifiers on a chess set no model has seen. The clearest next steps are training on more chess sets (for " +
    "example synthetic renders), running the detector on a crop of the board at higher resolution to find small and " +
    "hidden pawns, and a larger model size."),

  H1("References"),
  ...[
    "Masouris, A., & van Gemert, J. C. (2024). End-to-End Chess Recognition. VISAPP 2024. arXiv:2310.04086.",
    "Wölflein, G., & Arandjelović, O. (2021). Determining Chess Game State From an Image. Journal of Imaging, 7(6), 94. doi:10.3390/jimaging7060094.",
    "Czyzewski, M. A., Laskowski, A., & Wasik, S. (2017). Chessboard and Chess Piece Recognition with the Support of Neural Networks. arXiv:1708.03898.",
    "He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR 2016.",
    "Jocher, G., et al. (2026). Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models. arXiv:2606.03748.",
    "Jocher, G., & Qiu, J. (2024). Ultralytics YOLO11. github.com/ultralytics/ultralytics (AGPL-3.0).",
    "Fenit chessboard dataset. Mendeley Data, wpp9xnbcp6. CC BY 4.0.",
    "Roboflow Universe chess datasets: block/chess-pieces-wrdbb v3, fhv/chess-pieces-3 v2, mars-lab-2/getchess v1, chessvision-nuglh/chess-pieces-exoyp v1. CC BY 4.0.",
    "Stockfish chess engine, stockfishchess.org; python-chess, github.com/niklasf/python-chess.",
  ].map((t, i) => new Paragraph({ children: [new TextRun({ text: `[${i + 1}]  ${t}`, size: 19 })],
    spacing: { after: 80 }, indent: { left: 400, hanging: 400 } })),
];

// ---------- document ----------
const doc = new Document({
  creator: "Hashim Sultan", title: "ChessSnap: Final Report",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true, color: "1F3864" },
        paragraph: { spacing: { before: 300, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 23, bold: true, color: "2F5496" },
        paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
    { reference: "objectives", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: ["ChessSnap  ·  ", PageNumber.CURRENT], size: 18, color: "777777" })] })] }) },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT); });
