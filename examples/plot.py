"""Generate the README figure from the actual synthetic holdout predictions."""
from pathlib import Path
import tempfile
from xml.etree import ElementTree

from robotics_teacher.showcase import showcase
from robotics_teacher.training import read_svm, train_regression


def figure():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "run"
        report = showcase(root)

        def rows(split):
            return list(read_svm(root/"bundle", root/f"{split}.svm", split=split,
                                 expected_sha256=report["projections"][split]["sha256"],
                                 expected_index=report["index_sha256"]))

        _, weights, _ = train_regression(rows("train"), rows("validation"))
        actual, predicted = [], []
        for features, y in rows("test"):
            actual.append(y)
            predicted.append(sum(w*x for w, x in zip(weights, [1, *features], strict=True)))
    metrics = report["synthetic_cpu_regression"]
    loss, reference = metrics["test_mse"], metrics["train_mean_baseline_test_mse"]
    svg = ElementTree.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 760 370",
                              role="img")
    el = ElementTree.SubElement
    el(svg, "title").text = "Synthetic actions versus predicted actions on three held-out episodes"
    el(svg, "rect", width="760", height="370", rx="12", fill="#102336")
    text = el(svg, "g", {"font-family": "system-ui, sans-serif", "fill": "#fcfaf4"})
    el(text, "text", x="32", y="40", **{"font-size": "22", "font-weight": "bold"}).text = (
        "Synthetic feedback  /  33 held-out steps")
    el(text, "text", x="32", y="71", **{"font-size": "16"}).text = (
        f"Mean squared error     Model {loss:.6f}       Training mean {reference:.6f}")
    for y in (-1, -.5, 0, .5, 1):
        cy = 208 - 100*y
        el(svg, "line", x1="75", x2="720", y1=str(cy), y2=str(cy), stroke="#466075")
        el(text, "text", x="63", y=str(cy+5), **{"text-anchor": "end"}).text = f"{y:g}"
    for i, (start, end) in enumerate(((0, 10), (10, 21), (21, 33))):
        x0 = 84 + 220*i
        points = [(x0 + 181*(j-start)/(end-start-1), j) for j in range(start, end)]
        coordinates = " ".join(f"{x:.2f},{208-100*predicted[j]:.2f}" for x, j in points)
        el(svg, "polyline", points=coordinates, fill="none", stroke="#70e6da", **{"stroke-width": "3"})
        for x, j in points:
            el(svg, "circle", cx=f"{x:.2f}", cy=f"{208-100*actual[j]:.2f}", r="4", fill="#ffb365")
        el(text, "text", x=str(x0+90), y="330", **{"text-anchor": "middle"}).text = f"Episode {i+1}"
    el(text, "text", x="75", y="356", fill="#ffb365").text = "Dots · recorded action"
    el(text, "text", x="360", y="356", fill="#70e6da").text = "Line · predicted action"
    ElementTree.indent(svg)
    return ElementTree.tostring(svg, encoding="unicode")


if __name__ == "__main__":
    print(figure())
