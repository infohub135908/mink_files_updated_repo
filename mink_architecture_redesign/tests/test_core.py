"""No-pytest executable core checks for all three reference architectures."""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models import lm_loss, make_model, parameters


def main() -> None:
    torch.set_num_threads(1)
    for name in ("transformer", "delta", "hybrid"):
        torch.manual_seed(123); model=make_model(name); model.eval(); x=torch.randint(0,64,(2,33))
        y=model(x); assert y.shape==(2,33,64) and torch.isfinite(y).all()
        # Full suffix perturbation, including odd boundary conditions.
        for t in range(x.shape[1]):
            changed=x.clone(); changed[:,t+1:] = (changed[:,t+1:]+19)%64
            with torch.no_grad(): altered=model(changed)
            assert torch.equal(y[:,:t+1],altered[:,:t+1]), (name,t)
        model.train(); loss=lm_loss(model(x),x); loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        print(f"PASS {name}: parameters={parameters(model)}, state={model.recurrent_state_elements()}")
    print("PASS shapes, finite values, gradients, and exhaustive causal suffix perturbation")


if __name__ == "__main__": main()
