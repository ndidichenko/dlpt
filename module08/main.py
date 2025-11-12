import os
import torch
from tqdm.auto import tqdm

from engine import training_step, validation_step


def fit( 
        model,
        epochs,
        classes,
        loader_train,
        loader_test,
        loss_fn, 
        loss_weights,
        optimizer,
        lr_scheduler,
        encoder,
        metric_fn,
        nms_thresh,
        score_thresh, 
        device = "cpu",
        checkpoint_dir = "",
        visualizer = None,
    ):
        
        
        iterator = tqdm(range(epochs), dynamic_ncols=True)

        history = {"epoch": [], "train_loss": [], "test_loss": [],
                   "val_mAP": [], "val_mAP@50": []}

        for epoch in iterator:
            output_train = training_step(
                                model=model,
                                loader=loader_train,
                                loss_fn=loss_fn,
                                loss_weights=loss_weights,
                                optimizer=optimizer,
                                device=device,
                                prefix=f"[{epoch}/{epochs}]"
                            )
            output_test  = validation_step(
                                model=model,
                                loader=loader_test,
                                device=device,
                                loss_fn=loss_fn,
                                loss_weights=loss_weights,
                                metric_fn=metric_fn,
                                encoder=encoder,
                                nms_threshold=nms_thresh,
                                score_threshold=score_thresh,
                                prefix=f"[{epoch}/{epochs}]"
                            )
            

            if visualizer:
                visualizer.update_charts(
                                classes,
                                None, 
                                output_test["metrics"], 
                                output_train["total_loss"],
                                output_test["total_loss"],
                                output_train["cls_loss"],
                                output_train["loc_loss"],
                                output_test["cls_loss"],
                                output_test["loc_loss"],
                                optimizer.param_groups[0]['lr'],
                                epoch
                            )

            history["epoch"].append(epoch)
            history["train_loss"].append(output_train["total_loss"])
            history["test_loss"].append(output_test["total_loss"])
            history["val_mAP"].append(output_test["metrics"]["map"].numpy())
            history["val_mAP@50"].append(output_test["metrics"]["map_50"].numpy())

            if lr_scheduler is not None:
                 lr_scheduler.step()

            end_epoch_verbose(iterator, epoch, output_train, output_test)

            # Save model based on best validation mAP@50.
            best_acc = max(history["val_mAP@50"])
            current_acc = output_test["metrics"]["map_50"].numpy()

            if current_acc >= best_acc:
                torch.save(
                            model.state_dict(),
                            os.path.join(checkpoint_dir, model.__class__.__name__) + '_best.pth'
                          )

        return history

 


def end_epoch_verbose(iterator, epoch, output_train, output_test):

    val_map_50 = float(output_test["metrics"]["map_50"])
    train_loss = output_train["total_loss"]
    test_loss  = output_test["total_loss"]
    
    iterator.set_description(
        f"epoch: {epoch}, val_mAP@50: {val_map_50:.3f}, train_loss: {train_loss:.3f}, test_loss: {test_loss:.3f}"
        )
    

