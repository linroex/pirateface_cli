"""Select the exact GGUF file group shown on a Hugging Face model page."""

import json
from html.parser import HTMLParser

from pirateface._internal.http import SAME_HOST_AUTH, open_request
from pirateface.seed import hub
from pirateface.seed.user import SeedError


class _ModelPage(HTMLParser):
    def __init__(self):
        super().__init__()
        self.panels = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("data-target") == "ModelTensorsParams" and attrs.get("data-props"):
            self.panels.append(json.loads(attrs["data-props"]))


def _variants(repo, metadata):
    # The site panel reflects main, even when its query string contains a revision. Check that
    # main has not moved since the caller listed it, and reject HTML from a different snapshot.
    with open_request(
        f"{hub.HF}/{repo}", 30, headers={**hub.headers(), "Cache-Control": "no-cache"}, policy=SAME_HOST_AUTH
    ) as response:
        page = _ModelPage()
        page.feed(response.read().decode("utf-8"))
        page.close()
    panel = page.panels[0] if len(page.panels) == 1 else None
    if not isinstance(panel, dict) or panel.get("modelId") != repo:
        raise SeedError(f"{repo}: Hugging Face's GGUF quantization list is unavailable")
    model = panel.get("model")
    page_modified = model.get("lastModified") if isinstance(model, dict) else None
    current = hub._revision_info(repo, None)
    if (
        not page_modified
        or page_modified != metadata.get("lastModified")
        or not isinstance(current, dict)
        or page_modified != current.get("lastModified")
        or current.get("sha") != metadata["sha"]
    ):
        raise SeedError(f"{repo}: the Hugging Face GGUF list could not be verified against the current main commit")
    quant_data = panel.get("ggufQuantizationData")
    groups = quant_data.get("variantsByQuantizationLevels") if isinstance(quant_data, dict) else None
    if not isinstance(groups, dict) or not all(isinstance(group, list) for group in groups.values()):
        raise SeedError(f"{repo}: Hugging Face's GGUF quantization list is unavailable")
    variants = [variant for group in groups.values() for variant in group]
    if not all(isinstance(variant, dict) and isinstance(variant.get("label"), str) for variant in variants):
        raise SeedError(f"{repo}: Hugging Face returned an invalid GGUF quantization list")
    return variants


def select(repo, metadata, listed, label, include):
    """Return the selected, shared and documentation files from the pinned commit."""
    variants = _variants(repo, metadata)
    matches = [v for v in variants if v.get("label") == label]
    if len(matches) > 1:
        raise SeedError(f"{repo}: multiple GGUF entries are labeled {label!r}")
    if not matches:
        labels = ", ".join(sorted({v["label"] for v in variants}))
        raise SeedError(f"{repo}: GGUF quantization {label!r} not found. Available labels: {labels or 'none'}")
    paths = matches[0].get("filePaths")
    if not isinstance(paths, list) or not paths or not all(isinstance(path, str) and path for path in paths):
        raise SeedError(f"{repo}: Hugging Face returned no usable file paths for {label!r}")

    by_path = {file["path"]: file for file in listed}
    selected = set(paths).union(include)
    if missing := selected.difference(by_path):
        raise SeedError(f"{repo}: file paths absent from commit {metadata['sha']}: {', '.join(sorted(missing))}")
    selected.update({"LICENSE", "README.md"}.intersection(by_path))
    return [by_path[path] for path in sorted(selected)]
