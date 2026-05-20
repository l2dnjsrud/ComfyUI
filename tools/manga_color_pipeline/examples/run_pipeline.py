from __future__ import annotations

from manga_color_pipeline.color_panels import color_panels
from manga_color_pipeline.reassemble import reassemble_page
from manga_color_pipeline.split_panels import split_page


def main() -> None:
    original = "examples/page.png"
    split_dir = "outputs/example/split"
    colored_dir = "outputs/example/colored_panels"
    final = "outputs/example/final_colored_page.png"

    split_page(original, split_dir, settings_path="configs/default_settings.yaml")
    color_panels(
        layout_path=f"{split_dir}/layout.json",
        output_dir=colored_dir,
        settings_path="configs/default_settings.yaml",
        prompt_presets_path="configs/prompt_presets.yaml",
    )
    reassemble_page(original, f"{split_dir}/layout.json", colored_dir, final)


if __name__ == "__main__":
    main()
