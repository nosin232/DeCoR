for pred_len in 72 144 288
do
python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/materna/ \
  --data_path mt_1.csv \
  --model_id mt_1_$seq_len_$pred_len \
  --model DeCoR \
  --data custom \
  --features M \
  --seq_len 288 \
  --pred_len $pred_len \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 395 \
  --dec_in 395 \
  --c_out 395 \
  --d_route 512 \
  --train_epochs 50 \
  --patience 10 \
  --des 'exp' \
  --itr 1 \

done
done