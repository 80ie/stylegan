#!/usr/bin/env python3
"""Packages a v2 *_glsl.bin file into index.html, *_standalone.html, and *_web.zip
using the exact WebGL2 GLSL ES 3.00 template from notebooks/lsundog_glsl_distill.ipynb.
"""
import argparse
import ast
import base64
import json
import os
import struct
import zipfile


def load_html_template(nb_path: str) -> str:
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    cell7_src = "".join(nb["cells"][7]["source"])
    tree = ast.parse(cell7_src)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "WEBGL_HTML_TEMPLATE":
                    return ast.literal_eval(node.value)
    raise RuntimeError("WEBGL_HTML_TEMPLATE not found in notebook Cell 7")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bin_path", help="Path to v2 *_glsl.bin file")
    p.add_argument("--out-dir", default=None, help="Output directory (defaults to bin's parent dir)")
    p.add_argument("--notebook", default=os.path.join(os.path.dirname(__file__), "..", "notebooks", "lsundog_glsl_distill.ipynb"))
    args = p.parse_args()

    with open(args.bin_path, "rb") as f:
        payload = f.read()
    hdr_len = struct.unpack("<I", payload[:4])[0]
    meta = json.loads(payload[4 : 4 + hdr_len].decode("utf-8"))
    run_name = meta.get("run_name", os.path.splitext(os.path.basename(args.bin_path))[0])
    default_psi = float(meta.get("default_psi", 0.70))

    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.bin_path))
    os.makedirs(out_dir, exist_ok=True)
    bin_name = os.path.basename(args.bin_path)
    target_bin = os.path.join(out_dir, bin_name)
    if os.path.abspath(args.bin_path) != os.path.abspath(target_bin):
        with open(target_bin, "wb") as f:
            f.write(payload)

    template = load_html_template(args.notebook)
    html_base = (
        template
        .replace("__PAGE_TITLE__", f"{run_name} (GLSL StyleGAN2)")
        .replace("__DEFAULT_PSI__", f"{default_psi:.2f}")
        .replace("__DEFAULT_BIN_URL__", json.dumps("./" + bin_name))
    )

    index_path = os.path.join(out_dir, "index.html")
    with open(index_path, "w", encoding="utf-8") as f:
        f.write(html_base.replace("__INLINE_BIN_B64__", "null"))

    standalone_name = f"{run_name}_standalone.html"
    standalone_path = os.path.join(out_dir, standalone_name)
    b64 = base64.b64encode(payload).decode("ascii")
    with open(standalone_path, "w", encoding="utf-8") as f:
        f.write(html_base.replace("__INLINE_BIN_B64__", json.dumps(b64)))

    zip_path = os.path.join(out_dir, f"{run_name}_web.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in ("index.html", bin_name, standalone_name):
            zf.write(os.path.join(out_dir, fn), arcname=fn)

    print(f"Built web export in {out_dir}:")
    print(f"  index.html + {bin_name} ({len(payload)/1e6:.2f} MB)")
    print(f"  {standalone_name} ({os.path.getsize(standalone_path)/1e6:.2f} MB)")
    print(f"  {zip_path} ({os.path.getsize(zip_path)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
