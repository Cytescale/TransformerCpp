#include <iostream>
#include <cmath>
#include <torch/torch.h>


struct MultiHeadAttentionImpl : torch::nn::Module{
    int embed_dim;
    int num_head;
    int head_dim;
    torch::nn::Linear w_q{nullptr},w_v{nullptr},w_k{nullptr},w_o{nullptr};

    MultiHeadAttentionImpl(int embed_dim,int num_head):embed_dim(embed_dim),num_head(num_head){
        head_dim = embed_dim / num_head;
        w_q = register_module("w_q", torch::nn::Linear(embed_dim, embed_dim));
        w_k = register_module("w_k", torch::nn::Linear(embed_dim, embed_dim));
        w_v = register_module("w_v", torch::nn::Linear(embed_dim, embed_dim));
        w_o = register_module("w_o", torch::nn::Linear(embed_dim, embed_dim));
    }

    torch::Tensor forward(torch::Tensor x){
        auto B = x.size(0);
        auto T = x.size(1);
        auto Q = w_q(x);
        auto K = w_k(x);
        auto V = w_v(x);
        Q = Q.view({B,T,num_head,head_dim}).transpose(1,2);
        K = K.view({B,T,num_head,head_dim}).transpose(1,2);
        V = V.view({B,T,num_head,head_dim}).transpose(1,2);
        auto scores = torch::matmul(Q,K.transpose(-2,-1)) / std::sqrt((double)head_dim);
        auto attn = torch::softmax(scores, -1);
        auto context = torch::matmul(attn, V);
        context = context.transpose(1,2).contiguous().view({B, T, embed_dim});
        return w_o(context);
    }
};
TORCH_MODULE(MultiHeadAttention);


struct FeedForwardImpl : torch::nn::Module{
    torch::nn::Linear fc1{nullptr}, fc2{nullptr};

    FeedForwardImpl(int embded_dim,int hidden_dim){
        fc1 = register_module("fc1",torch::nn::Linear(embded_dim,hidden_dim));
        fc2 = register_module("fc2",torch::nn::Linear(hidden_dim,embded_dim));
    }

    torch::Tensor forward(torch::Tensor x){
        x  = torch::gelu(fc1(x));
        return fc2(x);
    }
};
TORCH_MODULE(FeedForward);


struct TransformerImpl : torch::nn::Module{

    MultiHeadAttention mha{nullptr};
    FeedForward ffn{nullptr};
    torch::nn::LayerNorm norm1{nullptr},norm2{nullptr};

    TransformerImpl(int embed_dim, int heads, int ff_dim) {
        mha = register_module("mha",MultiHeadAttention(embed_dim, heads));
        ffn = register_module("ffn",FeedForward(embed_dim, ff_dim));
        norm1 = register_module("norm1",torch::nn::LayerNorm(torch::nn::LayerNormOptions({embed_dim})));
        norm2 = register_module("norm2",torch::nn::LayerNorm(torch::nn::LayerNormOptions({embed_dim})));
    }

    torch::Tensor forward(torch::Tensor x) {

        // Self attention + residual
        auto attn_out = mha->forward(x);
        x = norm1(x + attn_out);

        // Feedforward + residual
        auto ffn_out = ffn->forward(x);
        x = norm2(x + ffn_out);

        return x;
    }
};
TORCH_MODULE(Transformer);


struct MiniTransformerImpl : torch::nn::Module {

    int vocab_size;
    int max_seq_len;
    int embed_dim;

    torch::nn::Embedding token_embedding{nullptr};
    torch::nn::Embedding pos_embedding{nullptr};

    torch::nn::ModuleList blocks;
    torch::nn::LayerNorm final_norm{nullptr};
    torch::nn::Linear lm_head{nullptr};

    MiniTransformerImpl(
        int vocab,
        int max_seq,
        int embed,
        int heads,
        int ff_dim,
        int num_layers)
        : vocab_size(vocab),
          max_seq_len(max_seq),
          embed_dim(embed) {

        token_embedding = register_module("token_embedding",torch::nn::Embedding(vocab, embed));
        pos_embedding = register_module("pos_embedding",torch::nn::Embedding(max_seq, embed));

        for (int i = 0; i < num_layers; i++) {
            blocks->push_back(Transformer(embed, heads, ff_dim));
        }
        register_module("blocks", blocks);

        final_norm = register_module("final_norm",torch::nn::LayerNorm(torch::nn::LayerNormOptions({embed})));
        lm_head = register_module("lm_head",torch::nn::Linear(embed, vocab));
    }

    torch::Tensor forward(torch::Tensor tokens) {
        // tokens: [B, T]

        auto B = tokens.size(0);
        auto T = tokens.size(1);

        auto positions =
            torch::arange(0, T, torch::kLong)
            .unsqueeze(0)
            .expand({B, T});

        auto x =
            token_embedding(tokens) +
            pos_embedding(positions);

        for (auto& block : *blocks) {
            x = block->as<Transformer>()->forward(x);
        }

        x = final_norm(x);

        return lm_head(x); // logits
    }
};
TORCH_MODULE(MiniTransformer);

int main() {

    torch::manual_seed(0);

    const int vocab_size = 5000;
    const int seq_len = 16;
    const int batch = 2;

    MiniTransformer model(
        vocab_size,
        seq_len,
        64,   // embedding
        8,    // heads
        256,  // ff dim
        2     // layers
    );

    auto input = torch::randint(0, vocab_size, {batch, seq_len}, torch::kLong);
    auto logits = model->forward(input);
    std::cout << "Output shape: " << logits << std::endl;
}