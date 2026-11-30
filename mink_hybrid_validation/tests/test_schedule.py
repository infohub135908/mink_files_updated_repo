"""Guard the declared hybrid schedule without pretending KDA/GDN are local."""
def schedule(recurrent: str, ratio: str="3:1") -> tuple[str,...]:
 if ratio=="3:1": return (recurrent,recurrent,recurrent,"GQA")*6
 if ratio=="1:1": return (recurrent,"GQA")*12
 raise ValueError(ratio)
def main():
 for recurrent in ("KDA","GDN"):
  x=schedule(recurrent);assert len(x)==24 and x.count(recurrent)==18 and x.count("GQA")==6
  y=schedule(recurrent,"1:1");assert len(y)==24 and y.count(recurrent)==12 and y.count("GQA")==12
 print("PASS declared 3:1 and 1:1 layer schedules; no recurrent approximation instantiated")
if __name__=="__main__":main()
