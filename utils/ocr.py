import os
import mimetypes
import base64
from pathlib import Path
from dotenv import load_dotenv
import datauri
from mistralai import Mistral


load_dotenv()


class OCR:
    def __init__(self, model: str = "mistral-ocr-latest") -> None:
        self.model = model
        self.api_key = os.getenv("MISTRAL_API_KEY")
        if not self.api_key:
            raise RuntimeError("MISTRAL_API_KEY not found in environment or .env file.")
        self.client = Mistral(api_key=self.api_key)

    def _image_to_datauri(self, image_path: Path) -> str:
        """
        Convert an image file to a data URI string.
        """
        mime_type, _ = mimetypes.guess_type(str(image_path))
        if mime_type is None:
            mime_type = "application/octet-stream"

        with image_path.open("rb") as f:
            data = f.read()

        b64 = base64.b64encode(data).decode("utf-8")
        return f"data:{mime_type};base64,{b64}"

    def _save_datauri_image(self, datauri_str: str, save_path: Path) -> None:
        """
        Decode a data URI string and save it to disk.
        """
        parsed = datauri.parse(datauri_str)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with save_path.open("wb") as f:
            f.write(parsed.data)
   
    def ocr_image_to_markdown(
        self,
        image_path: Path,
        output_dir: Path,
    ):
        """
        Run OCR on a single image and write a Markdown file (and extracted figures).
        """

        print(" OCR FUNCTION CALLED ")
        print("IMAGE PATH:", image_path)
        print("OUTPUT DIR:", output_dir)
        print("MISTRAL KEY:", os.environ.get("MISTRAL_API_KEY"))

        output_dir = output_dir / "ocr"
        output_dir.mkdir(parents=True, exist_ok=True)

        base_name = image_path.stem

        # Convert image to data URI
        doc_datauri = self._image_to_datauri(image_path)

        # Call Mistral OCR API
        ocr_response = self.client.ocr.process(
            model=self.model,
            document={
                "type": "image_url",
                "image_url": doc_datauri,
            },
            include_image_base64=True,
        )

        md_path = output_dir / f"{base_name}.md"
        fig_counter = 0

        with md_path.open("w", encoding="utf-8") as md_file:
            for page in ocr_response.pages:
                page_md = page.markdown

                for img in page.images:
                    fig_counter += 1
                    orig_ext = Path(img.id).suffix or ".jpg"
                    fig_name = f"{base_name}_fig_{fig_counter}{orig_ext}"
                    fig_path = output_dir / fig_name

                    self._save_datauri_image(img.image_base64, fig_path)

                    placeholder = f"![{img.id}]({img.id})"
                    replacement = f"![{fig_name}]({fig_name})"
                    page_md = page_md.replace(placeholder, replacement)

                md_file.write(page_md)
                md_file.write("\n\n")
