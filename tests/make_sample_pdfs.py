"""Generate two SYNTHETIC test papers with known facts on known pages.

These are made-up papers for testing retrieval only. Every number in them is
invented; never cite them. Usage:  python tests/make_sample_pdfs.py OUT_DIR
Needs:  pip install reportlab
"""

import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

FILLER = (
    "This paragraph is filler text that pads the section so the paper looks like a real one "
    "and chunks have realistic length. It repeats general statements about the study design, "
    "the motivation, and the scope of the evaluation without adding new facts. "
)

PAPERS = {
    "leaf-disease-mobilenet.pdf": {
        "title": "SYNTHETIC TEST PAPER: Lightweight CNNs for Leaf Disease Detection (2024)",
        "pages": [
            [("Abstract", "We study lightweight convolutional networks for detecting plant leaf diseases on phones. "
                          "A MobileNetV2 model reaches high accuracy on curated images but degrades in the field."),
             ("1 Introduction", "Crop disease costs farmers heavily. " + FILLER * 3)],
            [("2 Methodology", "We fine-tune MobileNetV2 pretrained on ImageNet. Training uses the Adam optimizer "
                               "with a learning rate of 0.001, batch size 32, for 30 epochs. Images are resized to 224 by 224. "
                               "We apply random flips and rotations as data augmentation. " + FILLER * 2)],
            [("3 Results", "On the PlantVillage test split the model reaches 94.2 percent accuracy and an F1 score of 0.93. "
                           "Inference takes 38 ms per image on a mid-range Android phone. " + FILLER * 2)],
            [("4 Limitations", "Accuracy drops to 71 percent on field images with complex backgrounds, because PlantVillage "
                               "images have plain backgrounds. With fewer than 2,000 training images the model overfits "
                               "unless augmentation is used. " + FILLER),
             ("5 Future Work", "We plan to collect field images and test background segmentation before classification."),
             ("References", "[1] Howard et al. MobileNets. 2017. [2] Hughes and Salathe. PlantVillage. 2015.")],
        ],
    },
    "serverless-inference.pdf": {
        "title": "SYNTHETIC TEST PAPER: Serverless versus Container Deployment for ML Inference (2025)",
        "pages": [
            [("Abstract", "We compare serverless functions and containers for serving machine learning models. "
                          "Serverless is cheaper at low traffic but suffers from cold starts."),
             ("1 Introduction", "Cloud deployment choices shape cost and latency. " + FILLER * 3)],
            [("2 System Design", "We deploy the same model on AWS Lambda and on Kubernetes pods behind a load balancer. "
                                 "Models range from 20 MB to 450 MB. " + FILLER * 2)],
            [("3 Results", "Cold starts add a median of 1.8 seconds of latency for models larger than 200 MB on Lambda. "
                           "Below 50 requests per minute, serverless costs 63 percent less than containers. "
                           "Above 400 requests per minute, containers are cheaper. " + FILLER * 2)],
            [("4 Limitations", "We tested only AWS Lambda in one region; other providers may behave differently. "
                               "We did not test GPU inference. " + FILLER),
             ("5 Conclusion", "Choose serverless for spiky, low traffic and containers for steady, high traffic."),
             ("References", "[1] Jonas et al. Cloud Programming Simplified. 2019.")],
        ],
    },
}


def build(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    for name, paper in PAPERS.items():
        story = [Paragraph(paper["title"], styles["Title"]), Spacer(1, 12)]
        for i, page in enumerate(paper["pages"]):
            if i:
                story.append(PageBreak())
            for heading, body in page:
                story += [Paragraph(heading, styles["Heading2"]), Paragraph(body, styles["BodyText"]), Spacer(1, 8)]
        SimpleDocTemplate(str(out_dir / name), pagesize=A4, title=paper["title"], author="Synthetic Test").build(story)
        print("wrote", out_dir / name)


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "sample_papers"))
