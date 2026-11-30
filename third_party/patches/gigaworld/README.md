# GigaWorld-1 stage-one memory fix

Both checkouts identify 0ad5e2b10424f6680f9836fd7055fb43d8e5855d. The Flexiv tree adds a memory helper and changes the transformer loader and stage-one trainer. Missing history projections initialize from the loaded input projection. The trainer enables their gradients after attaching LoRA and checks optimizer membership. The release initializes from the published scene LoRA and partial weights.
