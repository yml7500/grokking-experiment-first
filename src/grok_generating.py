import torch
import numpy as np
import torch.nn as nn

# a basic training loop, unused in the project -- simple examination
# of PyTorch capabilities.
a = torch.tensor([_ for _ in range(97)])
b = torch.tensor([_ for _ in range(97)])

grid = torch.meshgrid(a, b, indexing = "ij")

pairs = torch.stack(grid, dim=-1).reshape(-1, 2)
print(pairs)

class ModularMLP(nn.Module):
    def __init__(self, input_dim: int,
    output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Embedding(num_embeddings=97,
            embedding_dim=128
            ),
            nn.Flatten(),
            nn.Linear(in_features=256,
            out_features=128),
            nn.ReLU(),
            nn.Linear(in_features=128,
            out_features=128),
            nn.ReLU(),
            nn.Linear(in_features=128,
            out_features=97)
        )
    
    def forward(self, x):
        return self.net(x)
y = (pairs[:,0] + pairs[:,1]) % 97
perm = torch.randperm(len(pairs))
index = int(len(pairs) * 0.6)
test_data = perm[index:]
training_data = perm[:index]
train_input, train_expected = pairs[training_data], y[training_data]
test_input, test_expected = pairs[test_data], y[test_data]
model = ModularMLP(97,97)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.3)
for step in range(10000):
    model.train()
    optimizer.zero_grad()
    output = model(train_input)
    loss = criterion(output, train_expected)
    loss.backward()
    optimizer.step()

    if step % 500 == 0:
        model.eval()
        with torch.no_grad():
            test = model(test_input)
            test_loss = criterion(test, test_expected).item()
            test_accuracy = (test.argmax(dim = -1) == test_expected).float().mean().item()
            train_accuracy = (output.argmax(dim = -1) == train_expected).float().mean().item()

            print(                                                                                                                           
            f"step {step:5d} | train_loss={loss.item():.4f} train_acc={train_accuracy:.4f} | "                                                
            f"test_loss={test_loss:.4f} test_acc={test_accuracy:.4f}")


            