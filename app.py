from pathlib import Path
import io
import numpy as np,streamlit as st,torch
from PIL import Image
from src.models import build_model
from src.data import letterbox
from src.quantify import quantify

st.set_page_config(page_title="M-A segmentation",layout="wide")
st.title("M–A Constituent Segmentation and Quantitative Analysis")
st.caption("Binary segmentation: M–A constituent versus background")
files=sorted(Path("outputs/models").glob("*_best.pth"))
if not files: st.warning("Train a model first; checkpoints should be in outputs/models/."); st.stop()
choice=st.selectbox("Model",[p.name for p in files]); device="cuda" if torch.cuda.is_available() else "cpu"
ck=torch.load(Path("outputs/models")/choice,map_location=device); model=build_model(ck["architecture"]).to(device)
model.load_state_dict(ck["model"]); model.eval()
up=st.file_uploader("Upload SEM image",type=["tif","tiff","png","jpg","jpeg"])
scale=st.number_input("Calibration in µm/pixel (0 if unknown)",min_value=0.0,value=0.0,step=.001)
threshold=st.slider("Probability threshold",.05,.95,float(ck["threshold"]),.05)
if up:
    original=Image.open(up).convert("RGB"); inp=letterbox(original,ck["size"])
    arr=np.asarray(inp); x=torch.from_numpy(arr).permute(2,0,1).float()[None]/255
    with torch.no_grad(): prob=torch.sigmoid(model(x.to(device)))[0,0].cpu().numpy()
    mask=(prob>=threshold).astype("uint8"); overlay=arr.copy(); overlay[mask>0]=[255,30,30]
    blended=(.55*arr+.45*overlay).clip(0,255).astype("uint8")
    a,b=st.columns(2); a.image(original,caption="Original SEM image",use_container_width=True); b.image(blended,caption="M–A prediction overlay (model resolution)",use_container_width=True)
    summary,table=quantify(mask,scale if scale>0 else None)
    c=st.columns(3); c[0].metric("M–A area fraction",f"{summary['MA_area_fraction_percent']:.2f}%"); c[1].metric("Connected regions",summary["island_count"]); c[2].metric("Mean region area",f"{summary['mean_island_area_px2']:.1f} px²")
    st.info("Physical dimensions require a valid µm/pixel calibration. Connected regions may merge when neighbouring islands touch.")
    buf=io.BytesIO(); Image.fromarray(mask*255).save(buf,format="PNG")
    st.download_button("Download predicted mask",buf.getvalue(),"predicted_MA_mask.png","image/png")
    st.dataframe(table,use_container_width=True)
    st.download_button("Download island measurements CSV",table.to_csv(index=False),"MA_measurements.csv","text/csv")
