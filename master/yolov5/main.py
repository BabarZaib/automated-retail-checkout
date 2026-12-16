"""Retail checkout API. Azure price synchronisation is optional."""
import csv
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from starlette.responses import RedirectResponse

from detect import pre_detect

app = FastAPI(title="Retail Product Checkout")
PRICE_FILE = Path(__file__).parent / "price" / "price.csv"


def read_prices(data):
    rows = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    prices = {}
    for row in rows:
        product = row["Product_name"].strip()
        price = int(row["Price"])
        if not product or product in prices or price < 0:
            raise ValueError("Invalid product or price")
        prices[product] = price
    if not prices:
        raise ValueError("Empty price list")
    return prices


@app.get("/", include_in_schema=False)
def index():
    return RedirectResponse(url="/docs")


@app.post("/predict/image")
def predict_api(file: UploadFile = File(...)):
    """Count the products in one uploaded image and calculate each line amount."""
    prices = read_prices(PRICE_FILE.read_bytes())
    with TemporaryDirectory() as workspace:
        source = Path(workspace) / "checkout.png"
        try:
            with Image.open(file.file, formats=["JPEG", "PNG"]) as image:
                image.convert("RGB").save(source)
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise HTTPException(400, "Upload a valid JPEG or PNG.") from exc
        counts = pre_detect(source=str(source), out=str(Path(workspace) / "output"))

    bill = {name: prices[name] * qty if name in prices else "price not found"
            for name, qty in counts.items()}
    return {"qty": counts, "bill": bill}


def sync_prices(path):
    """Synchronise only when the operator has configured Azure Blob Storage."""
    account = os.getenv("AZURE_STORAGE_ACCOUNT")
    key = os.getenv("AZURE_STORAGE_KEY")
    container = os.getenv("AZURE_STORAGE_CONTAINER")
    if not any((account, key, container)):
        return False
    if not all((account, key, container)):
        raise HTTPException(503, "Incomplete Azure storage configuration.")
    from azure.storage.blob import BlockBlobService

    client = BlockBlobService(account_name=account, account_key=key)
    client.create_blob_from_path(container, "price.csv", str(path))
    return True


@app.post("/update_price")
def update_price(file: UploadFile = File(...)):
    """Replace the local price list after validation and any configured upload."""
    data = file.file.read()
    try:
        prices = read_prices(data)
    except (KeyError, ValueError, AttributeError, TypeError, csv.Error) as exc:
        raise HTTPException(400, "Expected unique Product_name values and nonnegative integer Price values.") from exc
    with TemporaryDirectory(dir=str(PRICE_FILE.parent)) as workspace:
        new_file = Path(workspace) / "price.csv"
        new_file.write_bytes(data)
        synced = sync_prices(new_file)
        new_file.replace(PRICE_FILE)
    return {"products": len(prices), "synced_to_azure": synced}
