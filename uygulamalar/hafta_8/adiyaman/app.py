from fastapi import FastAPI
from pydantic import BaseModel, StrictInt

class IkiSayi(BaseModel):
    a: int
    b: int


app = FastAPI()

@app.get("/")
def home():
    return {"Mesaj": "Uygulamaya hoş geldiniz."}

@app.get("/merhaba")
def merhaba():
    return {"Mesaj": "Merhaba Dünya!"}

@app.post("/topla")
def toplama(sayilar: IkiSayi):
    toplam = sayilar.a + sayilar.b
    return {"Sonuc": toplam}


# if __name__ == "__main__":