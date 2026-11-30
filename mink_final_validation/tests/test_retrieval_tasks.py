from pathlib import Path
import sys,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from retrieval_tasks import *
def main():
 g=torch.Generator().manual_seed(3);b=unique_associative(32,4,5,7,64,g);assert b.tokens.shape[1]==4*3+5+7+3
 for row in b.tokens:
  keys=row[:12:3];assert len(set(keys.tolist()))==4
 c=unique_associative(32,4,0,0,64,g,collision=True);assert c.metadata["resolution"]=="last preceding key wins"
 code=code_copy_batch(4,"path",32,260,8);assert code.tokens.shape==(4,65) and code.answers.shape==(4,32)
 print("PASS unique/collision associative generators and code-like byte retrieval protocol")
if __name__=="__main__":main()
