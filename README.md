Full workflow:


  Step 1: python train.py           --epochs 50   # Train VQ-VAE  
  Step 2: python train_prior.py     --vqvae-ckpt checkpoints/vqvae_best.pt --epochs 50  
  Step 3: python train_world_model.py --vqvae-ckpt checkpoints/vqvae_best.pt --epochs 50


Then:

  python app.py               # local, visit http://localhost:7860

to visualize results.

![](screenshot.png)