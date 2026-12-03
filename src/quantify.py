import cv2,numpy as np,pandas as pd
def quantify(mask,um_per_pixel=None):
    b=(mask>0).astype("uint8"); n,lab,stats,cent=cv2.connectedComponentsWithStats(b,8); rows=[]
    for i in range(1,n):
        area=int(stats[i,cv2.CC_STAT_AREA])
        if area<3: continue
        comp=(lab==i).astype("uint8"); cs,_=cv2.findContours(comp,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not cs: continue
        c=max(cs,key=cv2.contourArea); per=cv2.arcLength(c,True); w=stats[i,cv2.CC_STAT_WIDTH]; h=stats[i,cv2.CC_STAT_HEIGHT]
        deq=(4*area/np.pi)**.5
        rows.append({"island_id":len(rows)+1,"area_px2":area,"equivalent_diameter_px":deq,
                     "aspect_ratio_h_w":h/w if w else np.nan,"perimeter_px":per,
                     "circularity":4*np.pi*area/(per**2) if per else np.nan,
                     "centroid_x":cent[i][0],"centroid_y":cent[i][1],
                     "area_um2":area*um_per_pixel**2 if um_per_pixel else np.nan})
    df=pd.DataFrame(rows); s={"MA_area_fraction_percent":100*b.mean(),"island_count":len(df),
      "mean_island_area_px2":df.area_px2.mean() if len(df) else 0,
      "median_island_area_px2":df.area_px2.median() if len(df) else 0,
      "mean_equivalent_diameter_px":df.equivalent_diameter_px.mean() if len(df) else 0}
    return s,df
