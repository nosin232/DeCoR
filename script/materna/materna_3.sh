for pred_len in 72 144 288
do
python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/materna/ \
  --data_path mt_3.csv \
  --model_id mt_3_$seq_len_$pred_len \
  --model DeCoR \
  --data custom \
  --features M \
  --seq_len 288 \
  --pred_len $pred_len \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 305 \
  --dec_in 305 \
  --c_out 305 \
  --d_route 512 \
  --train_epochs 50 \
  --patience 10 \
  --des 'exp' \
  --itr 1 \

done
done