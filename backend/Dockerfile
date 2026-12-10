FROM golang:1.23-alpine AS build
WORKDIR /app
COPY go.mod main.go ./
RUN CGO_ENABLED=0 go build -trimpath -ldflags='-s -w' -o /beyond .
FROM alpine:3.21
RUN adduser -D -u 10001 beyond
WORKDIR /app
COPY --from=build /beyond /usr/local/bin/beyond
COPY models/tfidf.json models/tfidf.json
USER beyond
EXPOSE 8080
ENTRYPOINT ["beyond"]
